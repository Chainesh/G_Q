import os
import random
import time
from dataclasses import dataclass
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from stable_baselines3.common.buffers import ReplayBuffer
from torch.utils.tensorboard import SummaryWriter
# from scipy.stats import norm 
from collections import deque

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = random.randint(0,1000)
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = True
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "LunarLander-v2" 
    """the id of the environment"""
    total_timesteps: int = 1
    """total timesteps of the experiments"""
    learning_rate: float = 1.5e-4 
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = 10000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 1.0
    """the target network update rate"""
    target_network_frequency: int = 400
    """the timesteps it takes to update the target network"""
    batch_size: int = 128
    """the batch size of sample from the reply memory"""
    start_e: float = 1
    """the starting epsilon for exploration"""
    end_e: float = 0.05
    """the ending epsilon for exploration"""
    exploration_fraction: float = 0.5
    """the fraction of `total-timesteps` it takes from start-e to go end-e"""
    learning_starts: int = 10000
    """timestep to start learning"""
    train_frequency: int = 10
    """the frequency of training"""
    beta: float = 0.0125
    """for updating mixing coefficients"""
    
def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env
    return thunk   

# ALGO LOGIC: initialize agent here:
def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


class EpisodeMonitor:
    def __init__(self, target_return=225, window_size=50, writer=None):
        self.returns = deque(maxlen=window_size)
        self.target_return = target_return
        self.window_size = window_size
        self.writer = writer
    
    def update(self, episode_return, global_step):
        return_value = float(episode_return[0]) if hasattr(episode_return, '__len__') else float(episode_return)
        self.returns.append(return_value)
        current_avg = sum(self.returns) / len(self.returns) if self.returns else 0
        print(f"Episode return: {return_value:.2f}, Running average ({len(self.returns)}/{self.window_size}): {current_avg:.2f}")
        if self.writer is not None:
            self.writer.add_scalar("charts/running_average_return", current_avg, global_step)
            self.writer.add_scalar("charts/target_return", self.target_return, global_step)
        
    def should_stop(self):
        if len(self.returns) < self.window_size:
            return False
        avg_return = sum(self.returns) / self.window_size
        print(f"Checking stop condition - Current avg: {avg_return:.2f}, Target: {self.target_return}")
        return avg_return > self.target_return

class GaussianMixtureDQN(nn.Module):
    def __init__(self, env, n_gaussians=2):
        super().__init__()
        self.n_gaussians = n_gaussians
        self.n_actions = env.single_action_space.n
        self.mean_net = nn.Sequential(
            nn.Linear(np.array(env.single_observation_space.shape).prod(), 128),
            nn.ReLU(),
            nn.Linear(128, 84),
            nn.ReLU(),
            nn.Linear(84, self.n_actions * n_gaussians)
        )
        self.register_buffer("sigma", torch.ones((self.n_actions, n_gaussians))) # register buffer means gradients won't be computed but the values will be stored
        self.register_buffer("pi", torch.ones(self.n_actions, n_gaussians) / n_gaussians)

    def forward(self, x):
        means_full = self.mean_net(x).view(-1, self.n_actions, self.n_gaussians)
        q_values = (means_full * self.pi).sum(dim=-1)
        return q_values
  
    def predict_with_gaussians(self, x, action):
        means_full = self.mean_net(x).view(-1, self.n_actions, self.n_gaussians)
        batch_idx = torch.arange(means_full.shape[0], device=x.device)
        action = action.view(-1)
        means = means_full[batch_idx, action]
        return means

    def compute_responsibilities(self, state, action, target):
        means = self.predict_with_gaussians(state, action)
        with torch.no_grad():
            likelihoods = torch.zeros_like(means)    
            action = action.view(-1)
            target = target.unsqueeze(1)  
            for k in range(self.n_gaussians):
                distribution = torch.distributions.Normal(
                    means[:, k],
                    self.sigma[action, k].sqrt()
                )
                log_prob = distribution.log_prob(target.squeeze(-1))
                likelihoods[:, k] = self.pi[action, k] * torch.exp(log_prob) + 1e-10   
            total_likelihood = likelihoods.sum(dim=-1, keepdim=True)
            responsibilities = likelihoods / (total_likelihood)
        return responsibilities, means
    
    def update_mixing_coefficients(self, action, responsibilities):
        with torch.no_grad():
            old_pi = self.pi[action]
            new_pi = (1 - args.beta) * old_pi + args.beta * responsibilities
            # new_pi = responsibilities
            new_pi = new_pi / new_pi.sum(dim=1, keepdim=True)
            self.pi[action] = new_pi

if __name__ == "__main__":
    import stable_baselines3 as sb3

    if sb3.__version__ < "2.0":
        raise ValueError(
            """Ongoing migration: run the following command to install the new dependencies:

poetry run pip install "stable_baselines3==2.0.0a1"
"""
        )
    args = tyro.cli(Args)
    assert args.num_envs == 1, "vectorized envs are not supported at the moment"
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
    monitor = EpisodeMonitor(target_return=225, window_size=50, writer=writer)
    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    q_network = GaussianMixtureDQN(envs).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    # optimizer = ADOPT(q_network.parameters(), lr=args.learning_rate)
    target_network = GaussianMixtureDQN(envs).to(device)
    target_network.load_state_dict(q_network.state_dict())
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        handle_timeout_termination=False,
    )
    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):

        # ALGO LOGIC: put action logic here
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step)
        if random.random() < epsilon:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            q_values = q_network(torch.Tensor(obs).to(device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()
        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)
        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                    writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step) 

                    monitor.update(info["episode"]["r"], global_step)
                    if monitor.should_stop():

                        print(f"Solved environment at global step {global_step}! "
                              f"Average return over last {monitor.window_size} episodes: "
                              f"{sum(monitor.returns) / monitor.window_size:.2f}")
                        if args.save_model:
                            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
                            torch.save(q_network.state_dict(), model_path)
                            print(f"Model saved to {model_path}")
                        envs.close()
                        writer.close()
                        exit(0)  

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs
        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            if global_step % args.train_frequency == 0:
                data = rb.sample(args.batch_size)
                with torch.no_grad():
                    next_q_values = target_network(data.next_observations)
                    target_max, _ = next_q_values.max(dim=1)
                    td_target = data.rewards.flatten() + args.gamma * target_max * (1 - data.dones.flatten())
                
                means = q_network.predict_with_gaussians(data.observations, data.actions.flatten())

                responsibilities, _ = q_network.compute_responsibilities(
                    data.observations, 
                    data.actions.flatten(),
                    td_target
                )
                # print(responsibilities)

                total_loss = 0
                for k in range(q_network.n_gaussians):
                    mean_k = means[:, k]
                    error_k = td_target - mean_k
                    weighted_error = responsibilities[:, k] * error_k.pow(2)
                    loss_k = weighted_error.mean()
                    total_loss += loss_k


                if global_step % 100 == 0:
                    writer.add_scalar("losses/td_loss", total_loss, global_step)
                    writer.add_scalar("losses/q_values", means.mean().item(), global_step)
                    writer.add_scalar("losses/mean_responsibility", responsibilities.mean().item(), global_step)
                    print("SPS:", int(global_step / (time.time() - start_time)))
                    writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                # Update mixing coefficients (pi) gradually using beta
                q_network.update_mixing_coefficients(data.actions.flatten(), responsibilities)

            if global_step % args.target_network_frequency == 0:
                for target_network_param, q_network_param in zip(target_network.parameters(), q_network.parameters()):
                    target_network_param.data.copy_(
                        args.tau * q_network_param.data + (1.0 - args.tau) * target_network_param.data
                    )
                target_network.pi.copy_(q_network.pi)
                target_network.sigma.copy_(q_network.sigma)

    # if args.save_model:
    #     # model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
    #     # torch.save(q_network.state_dict(), model_path)
    #     # print(f"model saved to {model_path}")
    #     from cleanrl_utils.evals.dqn_eval import evaluate

    #     episodic_returns = evaluate(
    #         model_path,
    #         make_env,
    #         args.env_id,
    #         eval_episodes=10,
    #         run_name=f"{run_name}-eval",
    #         Model=GaussianMixtureDQN,
    #         device=device,
    #         epsilon=0.05,
    #     )
    #     for idx, episodic_return in enumerate(episodic_returns):
    #         print(f"Evaluating model.......................................{episodic_return}")
    #         writer.add_scalar("eval/episodic_return", episodic_return, idx)  

    envs.close()
    writer.close()