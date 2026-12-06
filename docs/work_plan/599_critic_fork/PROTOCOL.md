# 599. Paired updates from the SAC 399 champions

Question: do changes to the critic explain the actor's local deterioration,
or does the actor also move away when the critic remains at the champion?
This is a finite intervention on the archived three-action agent, not an
online deployment or a candidate for promotion.

Both seeds (7 and 19), epoch 6 and 16 respectively; actual Adam moments and
native learning rates from the files checked against the 597 hashes. No change
to the four-year 2020-2023 training interval, business clock, fees or sizing.
Collect one chronological account trajectory per champion on TRAIN, drawing
from its categorical probabilities. This is **new fixed replay**, not the
historic sequence of minibatches. Branches share transitions, 128 examples
per batch and random seeds at each optimizer step. No validation transitions
enter the replay. No hyperparameter search or early stopping.

After each native update, the intervention restores all online and target Q
tensors to champion values while leaving the actor and its optimizer running.
Calculate Q gradients in both branches to preserve joint gradient clipping.
Critic optimizer moments may advance but cannot change the frozen Q used at
the next step. Online Q dropout is still stochastic with matched draws; the
fixed reference refers to parameters and inference values, not training masks.

Measure steps 0, 1, 16, 64 and **128** (endpoint). Require exact initial
logits, parity with the 597 account, identical first-update losses and
actions, and unchanged frozen Q values on 512 TRAIN observations. Report
changes of action and signed champion-action margin on the fixed split,
and separately trade counts and complete account returns. Inference in
2024 is evaluation only, not an independent unused confirmation year.
Do not interpret 128 updates as 128 epochs. Discordant seed effects do not
support adopting critic freezing. Even a consistent local effect does not
establish convergence, historical causation or weekly retrainability.

To replay from the local archives on the same CUDA host, run from the
agent-multi checkout using its 399-compatible Python environment:

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
for seed in 19 7; do
  python tools/role599_critic_fork.py "$seed" "$HOME/.local/state/agent-multi/weight599" || exit 1
done
```

Each full replay checks the source data and champion hashes before measuring
anything. The seed reports record the sample-index digest, number of distinct
transitions used and count of nonzero rewards. Repeated samples are not
counted as new observations. The dispatcher only summarizes completed
reports; it does not start another GPU sweep.
