"""
DQN Server for Roblox TimeBomb Bot
===================================
Flask server with Deep Q-Network that learns from the bot's gameplay.

State (20 params): position, speed, walls, bomb info, players, etc.
Actions (8): adjust speed, turn, jump, flee direction, chase style, etc.

Usage:
  pip install flask torch numpy
  python server.py
  
Then use ngrok to expose:
  ngrok http 5000
"""

import os
import io
import json
import time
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
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[!] PyTorch not found. Install: pip install torch")
    print("[!] Running in RANDOM mode (no learning)")

STATE_SIZE = 20
ACTION_SIZE = 8
# /app persists on Railway - old deployment already saved here
SAVE_PATH = os.environ.get("WEIGHTS_PATH", "/app/dqn_weights.pth")
MEMORY_SIZE = 50000
BATCH_SIZE = 64
GAMMA = 0.95           # discount factor
LR = 0.001             # learning rate
EPSILON_START = 1.0     # full exploration at start
EPSILON_END = 0.05      # minimum exploration
EPSILON_DECAY = 0.9995  # decay per training step
TARGET_UPDATE = 500     # update target network every N steps
SAVE_INTERVAL = 200     # save weights every N training steps

if HAS_TORCH:
    class DQN(nn.Module):
        def __init__(self):
            super(DQN, self).__init__()
            self.net = nn.Sequential(
                nn.Linear(STATE_SIZE, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, ACTION_SIZE)
            )

        def forward(self, x):
            return self.net(x)

# ============================================
# DQN Agent
# ============================================
class Agent:
    def __init__(self):
        self.epsilon = EPSILON_START
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.train_steps = 0
        self.total_rewards = []
        self.episode_reward = 0.0
        self.last_state = None
        self.last_action = None

        if HAS_TORCH:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.policy_net = DQN().to(self.device)
            self.target_net = DQN().to(self.device)
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            self._load()
        else:
            self.device = None

    def _load(self):
        if not HAS_TORCH:
            return
        if os.path.exists(SAVE_PATH):
            try:
                data = torch.load(SAVE_PATH, map_location=self.device, weights_only=False)
                self.policy_net.load_state_dict(data["policy"])
                self.target_net.load_state_dict(data["target"])
                self.optimizer.load_state_dict(data["optimizer"])
                self.epsilon = data.get("epsilon", EPSILON_END)
                self.train_steps = data.get("train_steps", 0)
                print(f"[+] Loaded weights: epsilon={self.epsilon:.4f}, steps={self.train_steps}")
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
                "epsilon": self.epsilon,
                "train_steps": self.train_steps
            }, SAVE_PATH)
        except Exception as e:
            print(f"[!] Save failed: {e}")

    def select_action(self, state):
        """Epsilon-greedy action selection"""
        if not HAS_TORCH or random.random() < self.epsilon:
            return random.randint(0, ACTION_SIZE - 1)

        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(s)
            return q_values.argmax(dim=1).item()

    def remember(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.memory.append((state, action, reward, next_state, done))
        self.episode_reward += reward

    def train(self):
        """Train on a batch from replay buffer"""
        if not HAS_TORCH or len(self.memory) < BATCH_SIZE:
            return 0.0

        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)

        # Current Q values
        q_values = self.policy_net(states).gather(1, actions).squeeze()

        # Target Q values (Double DQN)
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze()
            next_q[dones] = 0.0
            target = rewards + GAMMA * next_q

        loss = nn.MSELoss()(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self.train_steps += 1

        # Decay epsilon
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

        # Update target network
        if self.train_steps % TARGET_UPDATE == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            print(f"[T] Target net updated at step {self.train_steps}")

        # Auto-save
        if self.train_steps % SAVE_INTERVAL == 0:
            self.save()
            print(f"[S] Saved at step {self.train_steps}, eps={self.epsilon:.4f}")

        return loss.item()

    def end_episode(self):
        self.total_rewards.append(self.episode_reward)
        avg = np.mean(self.total_rewards[-50:]) if self.total_rewards else 0
        print(f"[E] Episode {len(self.total_rewards)}: reward={self.episode_reward:.1f}, avg50={avg:.1f}, eps={self.epsilon:.4f}")
        self.episode_reward = 0.0


# ============================================
# Flask Server
# ============================================
app = Flask(__name__)
agent = Agent()
start_time = time.time()

# Action definitions (returned to Lua):
# 0: no change (let existing AI handle it)
# 1: boost speed to 1.0
# 2: reduce speed to 0.5
# 3: turn left 30deg
# 4: turn right 30deg
# 5: jump
# 6: prefer flee (increase flee commitment)
# 7: prefer chase (more aggressive)
ACTION_NAMES = ["noop", "boost", "slow", "left", "right", "jump", "flee", "chase"]


@app.route("/ping", methods=["GET"])
def ping():
    """Health check"""
    return jsonify({
        "status": "ok",
        "uptime": round(time.time() - start_time, 1),
        "epsilon": round(agent.epsilon, 4),
        "train_steps": agent.train_steps,
        "memory": len(agent.memory),
        "has_torch": HAS_TORCH
    })


@app.route("/act", methods=["POST"])
def act():
    """
    Receive state, return action.
    Body: { "state": [20 floats] }
    Response: { "action": int, "action_name": str }
    """
    try:
        data = request.get_json(force=True)
        state = data.get("state", [0] * STATE_SIZE)

        # Pad/trim to exact size
        state = (state + [0] * STATE_SIZE)[:STATE_SIZE]

        action = agent.select_action(state)
        agent.last_state = state
        agent.last_action = action

        return jsonify({
            "action": action,
            "action_name": ACTION_NAMES[action],
            "epsilon": round(agent.epsilon, 4)
        })
    except Exception as e:
        return jsonify({"error": str(e), "action": 0, "action_name": "noop"}), 200


@app.route("/reward", methods=["POST"])
def reward():
    """
    Receive reward for last action and new state, train.
    Body: { "state": [20 floats], "reward": float, "done": bool }
    """
    try:
        data = request.get_json(force=True)
        new_state = data.get("state", [0] * STATE_SIZE)
        new_state = (new_state + [0] * STATE_SIZE)[:STATE_SIZE]
        r = data.get("reward", 0.0)
        done = data.get("done", False)

        if agent.last_state is not None and agent.last_action is not None:
            agent.remember(agent.last_state, agent.last_action, r, new_state, done)

        # Train after accumulating enough samples
        loss = 0.0
        if len(agent.memory) >= BATCH_SIZE:
            loss = agent.train()

        if done:
            agent.end_episode()

        return jsonify({
            "ok": True,
            "loss": round(loss, 6),
            "memory": len(agent.memory),
            "epsilon": round(agent.epsilon, 4)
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
    return jsonify({
        "total_episodes": len(agent.total_rewards),
        "train_steps": agent.train_steps,
        "epsilon": round(agent.epsilon, 4),
        "memory_size": len(agent.memory),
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
    """Download weights as base64 string - save this locally!"""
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
            "epsilon": agent.epsilon,
            "size_kb": round(len(data) * 0.75 / 1024, 1)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/weights/upload", methods=["POST"])
def upload_weights():
    """Upload previously saved weights (base64) to restore brain after restart"""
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
            "epsilon": agent.epsilon
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 50)
    print("  DQN Server for Roblox TimeBomb Bot")
    print("=" * 50)
    print(f"  PyTorch: {'YES' if HAS_TORCH else 'NO (random mode)'}")
    print(f"  Device:  {agent.device}")
    print(f"  Epsilon: {agent.epsilon:.4f}")
    print(f"  Steps:   {agent.train_steps}")
    print(f"  Weights: {SAVE_PATH}")
    print(f"  Port:    {port}")
    print("=" * 50)
    print("  Endpoints:")
    print("    GET  /ping   - health check")
    print("    POST /act    - get action for state")
    print("    POST /reward - send reward + train")
    print("    POST /reset  - end episode")
    print("    GET  /stats  - training stats")
    print("    POST /save   - force save")
    print("=" * 50)
    print()
    app.run(host="0.0.0.0", port=port, debug=False)
