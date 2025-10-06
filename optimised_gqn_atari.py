import os
import random
import time
from dataclasses import dataclass
from collections import deque
import ale_py
import gymnasium as gym
gym.register_envs(ale_py)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from stable_baselines3.common.atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)
from stable_baselines3.common.buffers import ReplayBuffer
from torch.utils.tensorboard import SummaryWriter


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = random.randint(0,1000)
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "cleanRL"
    wandb_entity: str = None
    capture_video: bool = False
    save_model: bool = False
    upload_model: bool = False
    hf_entity: str = ""

    env_id: str = "PongNoFrameskip-v4"
    total_timesteps: int = 2_000_000
    learning_rate: float = 1e-4
    num_envs: int = 1
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.05
    target_network_frequency: int = 1_000
    batch_size: int = 256
    start_e: float = 1.0
    end_e: float = 0.01
    exploration_fraction: float = 0.10
    learning_starts: int = 80_000
    train_frequency: int = 4
    beta: float = 0.0125
    n_gaussians: int = 5
    encoder: str = "gqn"  # {"dqn", "impala"}
    target_return: int = 10000

def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = ClipRewardEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayScaleObservation(env)
        env = gym.wrappers.FrameStack(env, 4)
        env.action_space.seed(seed)
        return env
    return thunk


class DQNCNNEncoder(nn.Module):
    def __init__(self, in_ch: int = 4, out_dim: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(3136, out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


class GaussianMixtureDQN(nn.Module):
    def __init__(self, env, n_gaussians: int = 2, feat_dim: int = 512):
        super().__init__()
        self.n_gaussians = n_gaussians
        self.n_actions = env.single_action_space.n

        self.encoder = DQNCNNEncoder(in_ch=4, out_dim=feat_dim)
        self.mean_head = nn.Linear(feat_dim, self.n_actions * n_gaussians)

        self.register_buffer("sigma", torch.ones((self.n_actions, n_gaussians)))
        self.register_buffer("pi", torch.ones((self.n_actions, n_gaussians)) / n_gaussians)

    def _forward_means(self, x: torch.Tensor) -> torch.Tensor:
        x = x / 255.0
        feats = self.encoder(x)
        return self.mean_head(feats).view(-1, self.n_actions, self.n_gaussians)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        means_full = self._forward_means(x)
        return (means_full * self.pi).sum(dim=-1)

    def predict_with_gaussians(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        means_full = self._forward_means(x)
        batch_idx = torch.arange(means_full.shape[0], device=means_full.device)
        action = action.view(-1).long()
        return means_full[batch_idx, action]

    @torch.no_grad()
    def compute_responsibilities(self, state, action, target):
        means = self.predict_with_gaussians(state, action)
        action = action.view(-1)
        target = target.unsqueeze(1)
        
        likelihoods = torch.zeros_like(means)
        for k in range(self.n_gaussians):
            dist = torch.distributions.Normal(means[:, k], self.sigma[action, k].sqrt())
            likelihoods[:, k] = self.pi[action, k] * torch.exp(dist.log_prob(target.squeeze(-1))) + 1e-8
        
        responsibilities = likelihoods / likelihoods.sum(dim=-1, keepdim=True)
        return responsibilities, means

    @torch.no_grad()
    def update_mixing_coefficients(self, actions, responsibilities, beta):
        actions = actions.view(-1).long()
        B, K = responsibilities.shape
        
        sum_resp = torch.zeros(self.n_actions, K, device=self.pi.device, dtype=self.pi.dtype)
        count = torch.zeros(self.n_actions, device=self.pi.device, dtype=self.pi.dtype)
        
        actions_expanded = actions.unsqueeze(1).expand(-1, K)
        sum_resp.scatter_add_(0, actions_expanded, responsibilities)
        count.scatter_add_(0, actions, torch.ones(B, device=count.device))
        
        mask = (count > 0)
        if mask.any():
            r_mean = sum_resp[mask] / count[mask].unsqueeze(1)
            new_pi = self.pi.clone()
            new_pi[mask] = (1 - beta) * self.pi[mask] + beta * r_mean
            new_pi[mask] = new_pi[mask] / new_pi[mask].sum(dim=1, keepdim=True)
            self.pi.copy_(new_pi)


class EpisodeMonitor:
    def __init__(self, target_return=19, window_size=50, writer=None):
        self.returns = deque(maxlen=window_size)
        self.target_return = target_return
        self.window_size = window_size
        self.writer = writer

    def update(self, episode_return, global_step):
        return_value = float(episode_return[0]) if hasattr(episode_return, "__len__") else float(episode_return)
        self.returns.append(return_value)
        current_avg = sum(self.returns) / len(self.returns) if self.returns else 0.0
        print(f"Episode return: {return_value:.2f}, Running average ({len(self.returns)}/{self.window_size}): {current_avg:.2f}")
        if self.writer is not None:
            self.writer.add_scalar("charts/running_average_return", current_avg, global_step)
            self.writer.add_scalar("charts/target_return", self.target_return, global_step)

    def should_stop(self):
        if len(self.returns) < self.window_size:
            return False
        avg_return = sum(self.returns) / self.window_size
        return avg_return > self.target_return


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / float(duration)
    return max(slope * t + start_e, end_e)


if __name__ == "__main__":
    import stable_baselines3 as sb3
    if sb3.__version__ < "2.0":
        raise ValueError("Requires stable_baselines3>=2.0")

    args = tyro.cli(Args)
    assert args.num_envs == 1, "vectorized envs not supported"

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    
    if args.track:
        import wandb
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    monitor = EpisodeMonitor(target_return=args.target_return, window_size=50, writer=writer)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )

    q_network = GaussianMixtureDQN(envs, n_gaussians=args.n_gaussians).to(device)
    target_network = GaussianMixtureDQN(envs, n_gaussians=args.n_gaussians).to(device)
    target_network.load_state_dict(q_network.state_dict())

    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)

    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        optimize_memory_usage=True,
        handle_timeout_termination=False,
    )

    start_time = time.time()
    obs, _ = envs.reset(seed=args.seed)

    for global_step in range(args.total_timesteps):
        epsilon = linear_schedule(args.start_e, args.end_e, int(args.exploration_fraction * args.total_timesteps), global_step)
        
        if random.random() < epsilon:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            q_values = q_network(torch.as_tensor(obs, device=device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()

        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r'][0]}")
                    writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)

                    monitor.update(info["episode"]["r"], global_step)
                    if monitor.should_stop():
                        print(
                            f"Solved at step {global_step}! avg(last {monitor.window_size})="
                            f"{sum(monitor.returns) / monitor.window_size:.2f}"
                        )
                        envs.close()
                        writer.close()
                        raise SystemExit(0)


        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc and "final_observation" in infos:
                real_next_obs[idx] = infos["final_observation"][idx]
        
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)
        obs = next_obs

        if global_step > args.learning_starts and (global_step % args.train_frequency == 0):
            data = rb.sample(args.batch_size)

            with torch.no_grad():
                target_max = target_network(data.next_observations).max(dim=1)[0]
                td_target = data.rewards.flatten() + args.gamma * target_max * (1 - data.dones.flatten())

            means = q_network.predict_with_gaussians(data.observations, data.actions.flatten())
            responsibilities, _ = q_network.compute_responsibilities(data.observations, data.actions.flatten(), td_target)

            total_loss = sum((responsibilities[:, k] * (td_target - means[:, k]).pow(2)).mean() 
                           for k in range(q_network.n_gaussians))

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            q_network.update_mixing_coefficients(data.actions.flatten(), responsibilities, beta=args.beta)

            if args.tau < 1.0:
                with torch.no_grad():
                    for tp, p in zip(target_network.parameters(), q_network.parameters()):
                        tp.data.lerp_(p.data, args.tau)
                    target_network.pi.copy_(q_network.pi)
                    target_network.sigma.copy_(q_network.sigma)
            else:
                if global_step % args.target_network_frequency == 0:
                    target_network.load_state_dict(q_network.state_dict())

            if global_step % 100 == 0:
                writer.add_scalar("losses/td_loss", total_loss.item(), global_step)
                # writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    envs.close()
    writer.close()