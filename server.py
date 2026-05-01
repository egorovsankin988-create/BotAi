"""
PRO DQN Server for Roblox TimeBomb Bot
========================================
Dueling Double DQN with:
  - Prioritized Experience Replay (PER)
  - N-step returns (3-step)
  - NoisyNet layers (smart exploration, no epsilon)
  - Reward normalization (running mean/std)
  - Cosine LR scheduling
  - Anti-degeneration monitoring

State (20 params): position, speed, walls, bomb info, players, etc.
Actions (8): adjust speed, turn, jump, flee direction, chase style, etc.

Usage:
  pip install flask torch numpy
  python server.py
"""

import os
import io
import json
import time
import math
import random
import base64
import numpy as np
from collections import deque
from flask import Flask, request, jsonify

# ============================================
# Neural Network (PyTorch)
# ============================================
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[!] PyTorch not found. Install: pip install torch")
    print("[!] Running in RANDOM mode (no learning)")

STATE_SIZE = 20
ACTION_SIZE = 8
SAVE_PATH = os.environ.get("WEIGHTS_PATH", "/app/dqn_weights.pth")

# --- Hyperparameters ---
MEMORY_SIZE = 100000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 3e-4
LR_MIN = 1e-5
TARGET_UPDATE = 1000
SAVE_INTERVAL = 500
N_STEP = 3                # multi-step returns
PER_ALPHA = 0.6           # prioritization exponent
PER_BETA_START = 0.4      # importance sampling start
PER_BETA_END = 1.0        # importance sampling end (annealed)
PER_BETA_FRAMES = 200000  # frames to anneal beta over
PER_EPSILON = 1e-6         # small constant for priorities

# ============================================
# NoisyLinear Layer (replaces epsilon-greedy)
# ============================================
if HAS_TORCH:
    class NoisyLinear(nn.Module):
        """Factorised NoisyNet layer for exploration."""
        def __init__(self, in_features, out_features, sigma_init=0.5):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features

            self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
            self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
            self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))

            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_sigma = nn.Parameter(torch.empty(out_features))
            self.register_buffer('bias_epsilon', torch.empty(out_features))

            self.sigma_init = sigma_init
            self.reset_parameters()
            self.reset_noise()

        def reset_parameters(self):
            bound = 1 / math.sqrt(self.in_features)
            self.weight_mu.data.uniform_(-bound, bound)
            self.weight_sigma.data.fill_(self.sigma_init / math.sqrt(self.in_features))
            self.bias_mu.data.uniform_(-bound, bound)
            self.bias_sigma.data.fill_(self.sigma_init / math.sqrt(self.out_features))

        def _scale_noise(self, size):
            x = torch.randn(size, device=self.weight_mu.device)
            return x.sign().mul_(x.abs().sqrt_())

        def reset_noise(self):
            epsilon_in = self._scale_noise(self.in_features)
            epsilon_out = self._scale_noise(self.out_features)
            self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
            self.bias_epsilon.copy_(epsilon_out)

        def forward(self, x):
            if self.training:
                return F.linear(x,
                    self.weight_mu + self.weight_sigma * self.weight_epsilon,
                    self.bias_mu + self.bias_sigma * self.bias_epsilon)
            else:
                return F.linear(x, self.weight_mu, self.bias_mu)

    # ============================================
    # Dueling DQN Network
    # ============================================
    class DuelingDQN(nn.Module):
        """Dueling architecture with NoisyNet layers."""
        def __init__(self):
            super().__init__()
            # Shared feature extractor
            self.feature = nn.Sequential(
                nn.Linear(STATE_SIZE, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
            )
            # Value stream
            self.value_hidden = NoisyLinear(256, 128)
            self.value = NoisyLinear(128, 1)
            # Advantage stream
            self.advantage_hidden = NoisyLinear(256, 128)
            self.advantage = NoisyLinear(128, ACTION_SIZE)

        def forward(self, x):
            feat = self.feature(x)
            # Value
            v = F.relu(self.value_hidden(feat))
            v = self.value(v)
            # Advantage
            a = F.relu(self.advantage_hidden(feat))
            a = self.advantage(a)
            # Combine: Q = V + (A - mean(A))
            return v + a - a.mean(dim=1, keepdim=True)

        def reset_noise(self):
            self.value_hidden.reset_noise()
            self.value.reset_noise()
            self.advantage_hidden.reset_noise()
            self.advantage.reset_noise()

    # ============================================
    # Sum Tree for Prioritized Replay
    # ============================================
    class SumTree:
        """Binary tree for O(log n) priority sampling."""
        def __init__(self, capacity):
            self.capacity = capacity
            self.tree = np.zeros(2 * capacity - 1)
            self.data = [None] * capacity
            self.write = 0
            self.n_entries = 0

        def _propagate(self, idx, change):
            parent = (idx - 1) // 2
            self.tree[parent] += change
            if parent != 0:
                self._propagate(parent, change)

        def _retrieve(self, idx, s):
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                return idx
            if s <= self.tree[left]:
                return self._retrieve(left, s)
            else:
                return self._retrieve(right, s - self.tree[left])

        def total(self):
            return self.tree[0]

        def add(self, priority, data):
            idx = self.write + self.capacity - 1
            self.data[self.write] = data
            self.update(idx, priority)
            self.write = (self.write + 1) % self.capacity
            if self.n_entries < self.capacity:
                self.n_entries += 1

        def update(self, idx, priority):
            change = priority - self.tree[idx]
            self.tree[idx] = priority
            self._propagate(idx, change)

        def get(self, s):
            idx = self._retrieve(0, s)
            data_idx = idx - self.capacity + 1
            return idx, self.tree[idx], self.data[data_idx]

    # ============================================
    # Prioritized Experience Replay
    # ============================================
    class PrioritizedReplayBuffer:
        def __init__(self, capacity, alpha=PER_ALPHA):
            self.tree = SumTree(capacity)
            self.alpha = alpha
            self.max_priority = 1.0

        def __len__(self):
            return self.tree.n_entries

        def add(self, transition):
            priority = self.max_priority ** self.alpha
            self.tree.add(priority, transition)

        def sample(self, batch_size, beta):
            batch = []
            indices = []
            priorities = []
            segment = self.tree.total() / batch_size

            for i in range(batch_size):
                lo = segment * i
                hi = segment * (i + 1)
                s = random.uniform(lo, hi)
                idx, prio, data = self.tree.get(s)
                if data is None:
                    # fallback: resample
                    s = random.uniform(0, self.tree.total())
                    idx, prio, data = self.tree.get(s)
                if data is None:
                    continue
                batch.append(data)
                indices.append(idx)
                priorities.append(prio)

            if len(batch) == 0:
                return None, None, None

            probs = np.array(priorities) / (self.tree.total() + 1e-8)
            weights = (self.tree.n_entries * probs + 1e-8) ** (-beta)
            weights /= weights.max()

            return batch, indices, torch.FloatTensor(weights)

        def update_priorities(self, indices, td_errors):
            for idx, td in zip(indices, td_errors):
                priority = (abs(td) + PER_EPSILON) ** self.alpha
                self.max_priority = max(self.max_priority, priority)
                self.tree.update(idx, priority)

    # ============================================
    # Reward Normalizer (running statistics)
    # ============================================
    class RewardNormalizer:
        """Normalize rewards using running mean/variance."""
        def __init__(self, clip=10.0):
            self.mean = 0.0
            self.var = 1.0
            self.count = 0
            self.clip = clip

        def update(self, reward):
            self.count += 1
            if self.count == 1:
                self.mean = reward
                self.var = 0.0
            else:
                old_mean = self.mean
                self.mean += (reward - self.mean) / self.count
                self.var += (reward - old_mean) * (reward - self.mean)

        def normalize(self, reward):
            self.update(reward)
            std = max(math.sqrt(self.var / max(self.count, 1)), 0.01)
            normed = (reward - self.mean) / std
            return max(-self.clip, min(self.clip, normed))

        def state_dict(self):
            return {"mean": self.mean, "var": self.var, "count": self.count}

        def load_state_dict(self, d):
            self.mean = d.get("mean", 0.0)
            self.var = d.get("var", 1.0)
            self.count = d.get("count", 0)


# ============================================
# N-Step Return Buffer
# ============================================
class NStepBuffer:
    """Accumulates N transitions and computes multi-step return."""
    def __init__(self, n=N_STEP, gamma=GAMMA):
        self.n = n
        self.gamma = gamma
        self.buffer = deque(maxlen=n)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def is_ready(self):
        return len(self.buffer) == self.n

    def get(self):
        """Return (s0, a0, R_n, s_n, done_n) with n-step return."""
        state, action = self.buffer[0][0], self.buffer[0][1]
        R = 0.0
        for i in range(self.n):
            _, _, r, _, d = self.buffer[i]
            R += (self.gamma ** i) * r
            if d:
                next_state = self.buffer[i][3]
                return state, action, R, next_state, True
        next_state = self.buffer[-1][3]
        done = self.buffer[-1][4]
        return state, action, R, next_state, done

    def flush(self):
        """Flush remaining partial transitions at episode end."""
        results = []
        while len(self.buffer) > 0:
            state, action = self.buffer[0][0], self.buffer[0][1]
            R = 0.0
            for i in range(len(self.buffer)):
                _, _, r, _, d = self.buffer[i]
                R += (self.gamma ** i) * r
                if d:
                    break
            next_state = self.buffer[-1][3]
            done = self.buffer[-1][4]
            results.append((state, action, R, next_state, done))
            self.buffer.popleft()
        return results


# ============================================
# PRO Agent
# ============================================
class Agent:
    def __init__(self):
        self.frame_count = 0
        self.train_steps = 0
        self.total_rewards = []
        self.episode_reward = 0.0
        self.last_state = None
        self.last_action = None
        self.best_avg_reward = -999.0

        if HAS_TORCH:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.policy_net = DuelingDQN().to(self.device)
            self.target_net = DuelingDQN().to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()

            self.optimizer = optim.AdamW(self.policy_net.parameters(),
                                         lr=LR, weight_decay=1e-5)
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=5000, T_mult=2, eta_min=LR_MIN)

            self.memory = PrioritizedReplayBuffer(MEMORY_SIZE)
            self.nstep_buffer = NStepBuffer(N_STEP, GAMMA)
            self.reward_norm = RewardNormalizer(clip=5.0)

            self._load()
        else:
            self.device = None
            self.memory = deque(maxlen=1000)
            self.reward_norm = RewardNormalizer()
            self.nstep_buffer = NStepBuffer(N_STEP, GAMMA)

    def _load(self):
        if not HAS_TORCH or not os.path.exists(SAVE_PATH):
            return
        try:
            data = torch.load(SAVE_PATH, map_location=self.device, weights_only=False)
            self.policy_net.load_state_dict(data["policy"])
            self.target_net.load_state_dict(data["target"])
            self.optimizer.load_state_dict(data["optimizer"])
            self.train_steps = data.get("train_steps", 0)
            self.frame_count = data.get("frame_count", 0)
            self.best_avg_reward = data.get("best_avg", -999.0)
            if "reward_norm" in data:
                self.reward_norm.load_state_dict(data["reward_norm"])
            if "scheduler" in data:
                try:
                    self.scheduler.load_state_dict(data["scheduler"])
                except:
                    pass
            print(f"[+] Loaded PRO weights: steps={self.train_steps}, "
                  f"frames={self.frame_count}, best_avg={self.best_avg_reward:.2f}")
        except Exception as e:
            print(f"[!] Failed to load weights: {e}")

    def save(self):
        if not HAS_TORCH:
            return
        try:
            torch.save({
                "policy": self.policy_net.state_dict(),
                "target": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "train_steps": self.train_steps,
                "frame_count": self.frame_count,
                "best_avg": self.best_avg_reward,
                "reward_norm": self.reward_norm.state_dict(),
            }, SAVE_PATH)
        except Exception as e:
            print(f"[!] Save failed: {e}")

    def select_action(self, state):
        """NoisyNet exploration — no epsilon needed."""
        self.frame_count += 1
        if not HAS_TORCH:
            return random.randint(0, ACTION_SIZE - 1)

        self.policy_net.train()  # enable noise
        self.policy_net.reset_noise()
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(s)
            return q_values.argmax(dim=1).item()

    def remember(self, state, action, reward, next_state, done):
        """Add to N-step buffer, then to PER when ready."""
        normed_reward = self.reward_norm.normalize(reward)
        self.episode_reward += reward  # track raw reward

        self.nstep_buffer.add(state, action, normed_reward, next_state, done)

        if self.nstep_buffer.is_ready():
            s, a, R, ns, d = self.nstep_buffer.get()
            if HAS_TORCH:
                self.memory.add((s, a, R, ns, d))
            else:
                self.memory.append((s, a, R, ns, d))

        if done:
            for transition in self.nstep_buffer.flush():
                if HAS_TORCH:
                    self.memory.add(transition)
                else:
                    self.memory.append(transition)

    def train(self):
        """Train with Dueling DDQN + PER."""
        if not HAS_TORCH or len(self.memory) < BATCH_SIZE * 2:
            return 0.0

        # Anneal PER beta
        beta = min(PER_BETA_END,
                   PER_BETA_START + (PER_BETA_END - PER_BETA_START)
                   * self.frame_count / PER_BETA_FRAMES)

        result = self.memory.sample(BATCH_SIZE, beta)
        if result[0] is None:
            return 0.0
        batch, indices, weights = result
        weights = weights.to(self.device)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)

        # Reset noise for current forward pass
        self.policy_net.reset_noise()
        self.target_net.reset_noise()

        # Current Q
        q_values = self.policy_net(states).gather(1, actions).squeeze(1)

        # Double DQN target with N-step
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            next_q[dones] = 0.0
            target = rewards + (GAMMA ** N_STEP) * next_q

        # TD errors for priority update
        td_errors = (q_values - target).detach().cpu().numpy()

        # Weighted Huber loss (more stable than MSE)
        element_loss = F.smooth_l1_loss(q_values, target, reduction='none')
        loss = (element_loss * weights).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        self.scheduler.step()

        self.train_steps += 1

        # Update priorities
        self.memory.update_priorities(indices, td_errors)

        # Soft target update (smoother than hard copy)
        if self.train_steps % TARGET_UPDATE == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            print(f"[T] Target net hard-sync at step {self.train_steps}")

        # Auto-save + best model tracking
        if self.train_steps % SAVE_INTERVAL == 0:
            self.save()
            lr_now = self.optimizer.param_groups[0]['lr']
            print(f"[S] Saved step={self.train_steps}, lr={lr_now:.6f}, "
                  f"mem={len(self.memory)}")

        return loss.item()

    def end_episode(self):
        self.total_rewards.append(self.episode_reward)
        avg20 = np.mean(self.total_rewards[-20:]) if self.total_rewards else 0
        avg50 = np.mean(self.total_rewards[-50:]) if self.total_rewards else 0

        # Track best performance
        if len(self.total_rewards) >= 20 and avg20 > self.best_avg_reward:
            self.best_avg_reward = avg20
            self.save()
            print(f"[*] NEW BEST avg20={avg20:.2f} — saved!")

        ep = len(self.total_rewards)
        lr_now = 0
        if HAS_TORCH:
            lr_now = self.optimizer.param_groups[0]['lr']

        print(f"[E] Ep {ep}: R={self.episode_reward:.1f} | "
              f"avg20={avg20:.1f} avg50={avg50:.1f} | "
              f"best={self.best_avg_reward:.1f} | "
              f"lr={lr_now:.6f} | steps={self.train_steps}")

        self.episode_reward = 0.0


# ============================================
# Flask Server
# ============================================
app = Flask(__name__)
agent = Agent()
start_time = time.time()

ACTION_NAMES = ["noop", "boost", "slow", "left", "right", "jump", "flee", "chase"]


@app.route("/ping", methods=["GET"])
def ping():
    """Health check"""
    return jsonify({
        "status": "ok",
        "mode": "PRO (Dueling DDQN + PER + NoisyNet + N-step)",
        "uptime": round(time.time() - start_time, 1),
        "train_steps": agent.train_steps,
        "frames": agent.frame_count,
        "memory": len(agent.memory),
        "has_torch": HAS_TORCH,
        "best_avg": round(agent.best_avg_reward, 2)
    })


@app.route("/act", methods=["POST"])
def act():
    """Receive state, return action (NoisyNet exploration)."""
    try:
        data = request.get_json(force=True)
        state = data.get("state", [0] * STATE_SIZE)
        state = (state + [0] * STATE_SIZE)[:STATE_SIZE]

        action = agent.select_action(state)
        agent.last_state = state
        agent.last_action = action

        return jsonify({
            "action": action,
            "action_name": ACTION_NAMES[action],
            "epsilon": 0.0  # NoisyNet — no epsilon
        })
    except Exception as e:
        return jsonify({"error": str(e), "action": 0, "action_name": "noop"}), 200


@app.route("/reward", methods=["POST"])
def reward():
    """Receive reward + new state, train with PER."""
    try:
        data = request.get_json(force=True)
        new_state = data.get("state", [0] * STATE_SIZE)
        new_state = (new_state + [0] * STATE_SIZE)[:STATE_SIZE]
        r = data.get("reward", 0.0)
        done = data.get("done", False)

        # Hard clip extreme outliers before normalization
        r = max(-20.0, min(15.0, r))

        if agent.last_state is not None and agent.last_action is not None:
            agent.remember(agent.last_state, agent.last_action, r, new_state, done)

        loss = 0.0
        if len(agent.memory) >= BATCH_SIZE * 2:
            loss = agent.train()

        if done:
            agent.end_episode()

        return jsonify({
            "ok": True,
            "loss": round(loss, 6),
            "memory": len(agent.memory),
            "epsilon": 0.0
        })
    except Exception as e:
        return jsonify({"error": str(e), "ok": False}), 200


@app.route("/reset", methods=["POST"])
def reset():
    """Reset episode (death/respawn)"""
    agent.end_episode()
    agent.last_state = None
    agent.last_action = None
    return jsonify({"ok": True, "episodes": len(agent.total_rewards)})


@app.route("/stats", methods=["GET"])
def stats():
    """Training statistics"""
    recent = agent.total_rewards[-20:] if agent.total_rewards else []
    lr_now = 0
    if HAS_TORCH:
        lr_now = agent.optimizer.param_groups[0]['lr']
    return jsonify({
        "mode": "PRO",
        "total_episodes": len(agent.total_rewards),
        "train_steps": agent.train_steps,
        "frames": agent.frame_count,
        "memory_size": len(agent.memory),
        "lr": round(lr_now, 7),
        "best_avg_reward": round(agent.best_avg_reward, 2),
        "avg_reward_20": round(np.mean(recent), 2) if recent else 0,
        "last_rewards": [round(r, 1) for r in recent]
    })


@app.route("/save", methods=["POST"])
def force_save():
    """Force save weights"""
    agent.save()
    return jsonify({"ok": True, "path": SAVE_PATH})


@app.route("/weights/download", methods=["GET"])
def download_weights():
    """Download weights as base64 string"""
    if not HAS_TORCH:
        return jsonify({"error": "no torch"}), 400
    try:
        agent.save()
        with open(SAVE_PATH, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return jsonify({
            "ok": True,
            "weights_b64": data,
            "train_steps": agent.train_steps,
            "frames": agent.frame_count,
            "size_kb": round(len(data) * 0.75 / 1024, 1)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/weights/upload", methods=["POST"])
def upload_weights():
    """Upload previously saved weights (base64) to restore brain"""
    if not HAS_TORCH:
        return jsonify({"error": "no torch"}), 400
    try:
        data = request.get_json(force=True)
        b64 = data.get("weights_b64", "")
        if not b64:
            return jsonify({"error": "no weights_b64"}), 400
        raw = base64.b64decode(b64)
        with open(SAVE_PATH, "wb") as f:
            f.write(raw)
        agent._load()
        return jsonify({
            "ok": True,
            "train_steps": agent.train_steps,
            "frames": agent.frame_count
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 55)
    print("  PRO DQN Server for Roblox TimeBomb Bot")
    print("  Dueling DDQN + PER + NoisyNet + N-step")
    print("=" * 55)
    print(f"  PyTorch: {'YES' if HAS_TORCH else 'NO (random mode)'}")
    print(f"  Device:  {agent.device}")
    print(f"  Steps:   {agent.train_steps}")
    print(f"  Frames:  {agent.frame_count}")
    print(f"  Best:    {agent.best_avg_reward:.2f}")
    print(f"  Weights: {SAVE_PATH}")
    print(f"  Port:    {port}")
    print("=" * 55)
    print("  Endpoints:")
    print("    GET  /ping   - health check")
    print("    POST /act    - get action (NoisyNet)")
    print("    POST /reward - send reward + train (PER)")
    print("    POST /reset  - end episode")
    print("    GET  /stats  - training stats")
    print("    POST /save   - force save")
    print("=" * 55)
    print()
    app.run(host="0.0.0.0", port=port, debug=False)
