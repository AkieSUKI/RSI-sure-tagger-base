"""Use NeMo's PyTorch transducer losses on HIP, preserving sampled RNNT."""
import random


def hip_tdt_loss(original, config):
    import torch

    options = dict(config.get('tdt_kwargs', {}))
    if config.get('loss_name') != 'tdt':
        raise ValueError('HIP Parakeet expects the checkpoint TDT loss')
    if float(options.get('fastemit_lambda', 0)) != 0 or float(options.get('clamp', -1)) > 0:
        raise ValueError('PyTorch TDT does not implement nondefault FastEmit/clamping')
    durations = list(options['durations'])
    omega = float(options.get('omega', 0))
    if not 0 <= omega <= 1 or 0 not in durations or 1 not in durations:
        raise ValueError('invalid checkpoint TDT sampling/durations')

    class VectorizedTransducerLoss(torch.nn.Module):
        """RNNT/TDT forward algorithm with a vectorized U recurrence.

        The NeMo PyTorch fallback updates ``alpha[b, t, u]`` in nested Python
        loops.  On HIP this can take many minutes and lets one rank drift far
        enough behind the others to trip the DDP collective watchdog.  The
        only sequential dependency is along time.  For a fixed time row the
        zero-duration/token arc recurrence can be unrolled as

        ``alpha[u] = logsumexp(a[u], alpha[u-1] + x[u])``

        and evaluated with ``logcumsumexp(a - cumsum(x))``.  This keeps the
        same dynamic program while launching a small number of tensor kernels.
        """

        def __init__(self, blank, reduction, *, tdt_durations=None, sigma=0.0):
            super().__init__()
            self.blank = int(blank)
            self.reduction = reduction
            self.durations = tuple(tdt_durations or ())
            self.sigma = float(sigma)
            self.is_tdt = bool(self.durations)

        def _finish(self, log_alpha, acts, input_lengths, target_lengths):
            batch = torch.arange(log_alpha.shape[0], device=log_alpha.device)
            t = input_lengths.to(torch.long) - 1
            u = target_lengths.to(torch.long)
            final = log_alpha[batch, t, u] + acts[batch, t, u, self.blank]
            if self.reduction == 'mean_batch':
                return (-final).mean()
            if self.reduction == 'mean':
                return (-final / target_lengths).mean()
            if self.reduction == 'sum':
                return (-final).sum()
            if self.reduction == 'mean_volume':
                return (-final).sum() / target_lengths.sum()
            return -final

        def _finish_tdt(self, log_alpha, label_acts, duration_acts,
                        input_lengths, target_lengths):
            """Sum the valid final positive-duration blank arcs."""
            batch = torch.arange(log_alpha.shape[0], device=log_alpha.device)
            target = target_lengths.to(torch.long)
            terms = []
            for duration, duration_index in (
                    (duration, index) for index, duration in enumerate(self.durations)
                    if duration > 0):
                time = input_lengths.to(torch.long) - duration
                valid = time >= 0
                time = time.clamp_min(0)
                term = (log_alpha[batch, time, target]
                        + label_acts[batch, time, target, self.blank]
                        + duration_acts[batch, time, target, duration_index])
                terms.append(torch.where(valid, term,
                                         term.new_full(term.shape, float('-inf'))))
            final = torch.logsumexp(torch.stack(terms, dim=0), dim=0)
            losses = -final
            if self.reduction == 'mean_batch':
                return losses.mean()
            if self.reduction == 'mean':
                return (losses / target_lengths).mean()
            if self.reduction == 'sum':
                return losses.sum()
            if self.reduction == 'mean_volume':
                return losses.sum() / target_lengths.sum()
            return losses

        def _rnnt(self, logits, targets, input_lengths, target_lengths):
            acts = torch.log_softmax(logits, dim=-1)
            batch, steps, labels, _ = acts.shape
            alpha = acts.new_full((batch, steps, labels), float('-inf'))
            prefix = acts.new_zeros(batch, labels)
            for t in range(steps):
                if t == 0:
                    incoming = acts.new_full((batch, labels), float('-inf'))
                    incoming[:, 0] = 0
                else:
                    incoming = alpha[:, t - 1] + acts[:, t - 1, :, self.blank]
                token = acts.new_zeros(batch, labels)
                if labels > 1:
                    index = targets[:, :labels - 1].to(torch.long)
                    token[:, 1:] = torch.gather(acts[:, t, :labels - 1], 2,
                                                  index.unsqueeze(-1)).squeeze(-1)
                prefix[:, 0] = 0
                if labels > 1:
                    prefix[:, 1:] = torch.cumsum(token[:, 1:], dim=1)
                alpha[:, t] = prefix + torch.logcumsumexp(incoming - prefix, dim=1)
            return self._finish(alpha, acts, input_lengths, target_lengths)

        def _tdt(self, logits, targets, input_lengths, target_lengths):
            durations = self.durations
            n_durations = len(durations)
            label_acts = logits[..., :-n_durations]
            duration_acts = logits[..., -n_durations:]
            label_acts = torch.log_softmax(label_acts, dim=-1) - self.sigma
            duration_acts = torch.log_softmax(duration_acts, dim=-1)
            batch, steps, labels, _ = label_acts.shape
            alpha = label_acts.new_full((batch, steps, labels), float('-inf'))
            prefix = label_acts.new_zeros(batch, labels)
            duration_to_index = {duration: index for index, duration in enumerate(durations)}
            zero_index = duration_to_index[0]
            positive = [(duration, duration_to_index[duration])
                        for duration in durations if duration > 0]
            for t in range(steps):
                incoming = label_acts.new_full((batch, labels), float('-inf'))
                if t == 0:
                    incoming[:, 0] = 0
                for duration, duration_index in positive:
                    if t < duration:
                        continue
                    source = alpha[:, t - duration]
                    blank = label_acts[:, t - duration, :, self.blank]
                    duration_score = duration_acts[:, t - duration, :, duration_index]
                    incoming = torch.logaddexp(incoming, source + blank + duration_score)
                    if labels > 1:
                        index = targets[:, :labels - 1].to(torch.long)
                        token_score = torch.gather(
                            label_acts[:, t - duration, :labels - 1], 2,
                            index.unsqueeze(-1)).squeeze(-1)
                        token_score = (source[:, :labels - 1] + token_score
                                       + duration_acts[:, t - duration, :labels - 1,
                                                       duration_index])
                        token_score = torch.cat(
                            [token_score.new_full((batch, 1), float('-inf')),
                             token_score], dim=1)
                        incoming = torch.logaddexp(incoming, token_score)
                token = label_acts.new_zeros(batch, labels)
                if labels > 1:
                    index = targets[:, :labels - 1].to(torch.long)
                    token_score = torch.gather(label_acts[:, t, :labels - 1], 2,
                                               index.unsqueeze(-1)).squeeze(-1)
                    token_score = token_score + duration_acts[:, t, :labels - 1, zero_index]
                    token[:, 1:] = token_score
                prefix[:, 0] = 0
                if labels > 1:
                    prefix[:, 1:] = torch.cumsum(token[:, 1:], dim=1)
                alpha[:, t] = prefix + torch.logcumsumexp(incoming - prefix, dim=1)
            return self._finish_tdt(alpha, label_acts, duration_acts,
                                    input_lengths, target_lengths)

        def forward(self, log_probs, targets, input_lengths, target_lengths):
            if self.is_tdt:
                return self._tdt(log_probs.float(), targets, input_lengths, target_lengths)
            return self._rnnt(log_probs.float(), targets, input_lengths, target_lengths)

    class SampledTDT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tdt = VectorizedTransducerLoss(
                original._blank, original.reduction, tdt_durations=durations,
                sigma=float(options.get('sigma', 0)))
            self.rnnt = VectorizedTransducerLoss(original._blank, original.reduction)

        def forward(self, log_probs, targets, input_lengths, target_lengths):
            # NeMo GPUTDT samples one branch per batch. The RNNT branch uses
            # token logits only, without duration probabilities or sigma.
            use_rnnt = random.uniform(0, 1) < omega
            loss = self.rnnt if use_rnnt else self.tdt
            if use_rnnt:
                log_probs = log_probs[..., :-len(durations)].contiguous()
            return loss(log_probs=log_probs.float(), targets=targets,
                        input_lengths=input_lengths, target_lengths=target_lengths)

    return SampledTDT()
