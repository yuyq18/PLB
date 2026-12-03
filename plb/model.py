"""PLB objectives on T5 and Llama recommendation backbones."""

import torch
from torch.nn import functional as F
from transformers import LlamaForCausalLM, T5ForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast


class PrefixBalance:
    def init_balance(self):
        settings = self.config.plb
        self.group_token_ids = settings['group_token_ids']
        self.eta_dro = settings['eta_dro']
        self.erm_alpha = settings['erm_alpha']
        self.adaptive_bias_scale = settings['adaptive_bias_scale']
        groups = len(self.group_token_ids)
        self.register_buffer('group_prob_running_avg', torch.full((groups,), 0.5))
        self.register_buffer('group_step_weights',
                             torch.full((groups, settings['target_length']), 1.0 / groups))

    def balance_loss(self, logits, labels, groups):
        """Mix token ERM with GroupDRO over all prefix mean losses.

        Probability EMA and the routing bias are used during training. Prefix
        adversarial weights are updated on every labeled batch, including
        validation, following the main experiment's validation protocol.
        """
        valid = labels.ne(-100)
        if self.training:
            with torch.no_grad():
                probabilities = logits.detach().softmax(-1)
                targets = labels.masked_fill(~valid, 0)
                probabilities = probabilities.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                for group in groups.unique():
                    mask = groups.eq(group).unsqueeze(1) & valid
                    if mask.any():
                        self.group_prob_running_avg[group] = (
                            0.99 * self.group_prob_running_avg[group]
                            + 0.01 * probabilities[mask].mean()
                        )
            log_scores = (self.group_prob_running_avg + 1e-8).log()
            biases = self.adaptive_bias_scale * (log_scores - log_scores.mean())
            update = torch.zeros_like(logits)
            update[:, 0, self.group_token_ids] = biases
            logits = logits + update

        token_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
            ignore_index=-100, reduction='none',
        ).view_as(labels)
        steps = torch.arange(1, labels.shape[1] + 1, device=labels.device).unsqueeze(0)
        prefix_mean = (token_loss * valid).cumsum(1) / (steps + 1e-8)
        length = labels.shape[1]
        with torch.no_grad():
            for group in groups.unique():
                mask = groups.eq(group)
                counts = valid[mask].sum(0)
                group_mean = (prefix_mean[mask] * valid[mask]).sum(0) / (counts + 1e-8)
                weights = self.group_step_weights[group, :length]
                factor = (self.eta_dro * group_mean).exp().clamp(max=1e3)
                self.group_step_weights[group, :length] = torch.where(
                    counts > 0, weights * factor, weights,
                )
            weights = self.group_step_weights[:, :length]
            weights.div_(weights.sum(0, keepdim=True) + 1e-8)

        prefix_weights = self.group_step_weights[groups, :length] * valid / steps
        effective = prefix_weights.flip(1).cumsum(1).flip(1)
        denominator = valid.sum() + 1e-8
        dro = (effective * token_loss * valid).sum() / denominator
        erm = (token_loss * valid).sum() / denominator
        return logits, (1 - self.erm_alpha) * dro + self.erm_alpha * erm


class PLBT5(PrefixBalance, T5ForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        self.init_balance()

    def forward(self, input_ids=None, attention_mask=None, labels=None, groups=None, **kwargs):
        kwargs.pop('num_items_in_batch', None)
        if labels is not None and kwargs.get('decoder_input_ids') is None:
            kwargs['decoder_input_ids'] = self._shift_right(labels)
        output = super().forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        if labels is not None:
            logits, loss = self.balance_loss(output.logits, labels, groups)
            output['logits'], output['loss'] = logits, loss
        return output


class PLBLlama(PrefixBalance, LlamaForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.init_balance()

    def forward(self, input_ids=None, attention_mask=None, labels=None, groups=None,
                past_key_values=None, position_ids=None, cache_position=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        kwargs.pop('num_items_in_batch', None)
        kwargs.pop('return_dict', None)
        history = self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            cache_position=cache_position, use_cache=True, **kwargs,
        )
        loss = None
        if labels is not None:
            cache = DynamicCache.from_legacy_cache(history.past_key_values.to_legacy_cache())
            target = self.model(
                input_ids=labels,
                attention_mask=torch.cat([attention_mask, torch.ones_like(labels)], 1),
                past_key_values=cache, use_cache=use_cache, **kwargs,
            )
            hidden = torch.cat([history.last_hidden_state[:, -1:],
                                target.last_hidden_state[:, :-1]], 1)
            logits, loss = self.balance_loss(self.lm_head(hidden), labels, groups)
        else:
            indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(history.last_hidden_state[:, indices])
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=history.past_key_values,
            hidden_states=history.hidden_states, attentions=history.attentions,
        )


MODELS = {'t5': PLBT5, 'llama': PLBLlama}
