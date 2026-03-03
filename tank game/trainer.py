# -*- coding: utf-8 -*-
"""
CDS524 Reinforcement Learning Course Assignment - DQN Training Module
trainer.py - Encapsulates training logic, experience replay, model save/load, training curve
"""

import pygame
import numpy as np
import pickle
import os
import matplotlib
matplotlib.use('Agg')  # Non-display backend, compatible with Colab
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple

from game_classes import Game, SCREEN_WIDTH, SCREEN_HEIGHT, ACTION_NAMES
from dqn_model import DQNAgent, ReplayBuffer, STATE_DIM


# ==================== Configurable Training Parameters ====================
TRAIN_EPISODES = 5000
LEARNING_RATE = 0.0005
GAMMA = 0.98
BATCH_SIZE = 128
EPSILON_INIT = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.99
REPLAY_CAPACITY = 20000
TARGET_UPDATE_FREQ = 5
MODEL_SAVE_PATH = "dqn_tank_model.pth"
REPLAY_SAVE_PATH = "replay_buffer.pkl"
TRAIN_CURVE_PATH = "training_curve.png"

# Action space size (including shooting)
NUM_ACTIONS = 6


class Trainer:
    """
    DQN training class: encapsulates complete training process
    Implements epsilon-greedy, reward calculation, model save/load
    """
    
    def __init__(self, screen: Optional[pygame.Surface] = None,
                 episodes: int = TRAIN_EPISODES, lr: float = LEARNING_RATE,
                 gamma: float = GAMMA, batch_size: int = BATCH_SIZE,
                 epsilon: float = EPSILON_INIT, epsilon_min: float = EPSILON_MIN,
                 epsilon_decay: float = EPSILON_DECAY):
        """
        Args:
            screen: Pygame window, can be None for Colab
            episodes: Number of training episodes
            lr, gamma, batch_size: DQN parameters
            epsilon, epsilon_min, epsilon_decay: Exploration strategy parameters
        """
        self.screen = screen
        self.episodes = episodes
        self.batch_size = batch_size
        
        self.agent = DQNAgent(
            state_dim=STATE_DIM,
            action_dim=NUM_ACTIONS,
            lr=lr, gamma=gamma,
            epsilon=epsilon, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay
        )
        self.replay_buffer = ReplayBuffer(capacity=REPLAY_CAPACITY)
        self.game = Game(screen=screen)
        
        # Training statistics
        self.episode_rewards: List[float] = []
        self.episode_steps: List[int] = []
        self.epsilon_history: List[float] = []
        
        # Player automatic behavior (player automatically moves and shoots during training)
        self.player_shoot_cooldown = 0
        self.player_move_timer = 0
        
    def _auto_player_behavior(self) -> None:
        """Player automatic movement and shooting in training mode - more aggressive behavior"""
        if not self.game.player or not self.game.player.alive:
            return
            
        # More frequent shooting
        self.player_shoot_cooldown -= 1
        if self.player_shoot_cooldown <= 0:
            self.game.handle_player_shoot()
            self.player_shoot_cooldown = 20  # Reduce shooting interval
            
        # More aggressive movement (actively track enemy)
        self.player_move_timer += 1
        if self.player_move_timer >= 3 and self.game.enemy and self.game.enemy.alive:  # Increase movement frequency
            self.player_move_timer = 0
            dx = dy = 0
            # More aggressively approach enemy
            if self.game.player.x < self.game.enemy.x - 30:
                dx = self.game.player.speed
                self.game.player.direction = 3
            elif self.game.player.x > self.game.enemy.x + 30:
                dx = -self.game.player.speed
                self.game.player.direction = 2
            if self.game.player.y < self.game.enemy.y - 30:
                dy = self.game.player.speed
                self.game.player.direction = 1
            elif self.game.player.y > self.game.enemy.y + 30:
                dy = -self.game.player.speed
                self.game.player.direction = 0
            self.game.player.move(dx, dy, self.game.walls)
            
    def run_episode(self, episode: int, render: bool = True) -> Tuple[float, int]:
        """
        Run one training episode
        
        Returns:
            (cumulative_reward, steps)
        """
        self.game.reset()
        state = self.game.get_state()
        total_reward = 0.0
        steps = 0
        
        while self.game.running and self.game.enemy and self.game.enemy.alive:
            # Agent selects action
            action = self.agent.select_action(state, training=True)
            
            # 玩家自动行为（更积极的移动和射击）
            self._auto_player_behavior()
            
            # 游戏步进 - 传递bullets参数以支持射击
            next_state, reward, done = self.game.step(action, self.game.bullets)
            
            # Store in replay buffer
            self.replay_buffer.push(state, action, reward, next_state, done)
            
            # Training
            loss = self.agent.train_step(self.replay_buffer, self.batch_size)
            
            state = next_state
            total_reward += reward
            steps += 1
            
            # Render (only in non-headless mode)
            if render and self.screen and not os.environ.get('SDL_VIDEODRIVER') == 'dummy':
                self.game.draw()
                # Display training info
                font = pygame.font.Font(None, 24)
                info = f"Episode: {episode} | Step: {steps} | Reward: {total_reward:.1f} | Epsilon: {self.agent.epsilon:.3f}"
                text = font.render(info, True, (255, 255, 255))
                self.screen.blit(text, (10, 10))
                pygame.display.flip()
                # Reduce delay, increase training speed
                pygame.time.delay(5)  # ~200fps
                
            if done:
                break
                
            # Limit max steps per episode
            if steps >= 300:  # Reduce max steps, speed up training
                break
                
        # Decay epsilon
        self.agent.decay_epsilon()
        
        # Periodically update target network
        if episode % TARGET_UPDATE_FREQ == 0:
            self.agent.update_target_net()
            
        return total_reward, steps
    
    def train(self, render: bool = True) -> None:
        """Execute complete training process"""
        print(f"Starting training, total {self.episodes} episodes")
        print(f"Parameters: lr={LEARNING_RATE}, gamma={GAMMA}, batch_size={BATCH_SIZE}")
        print("-" * 50)
        
        for ep in range(1, self.episodes + 1):
            reward, steps = self.run_episode(ep, render=render)
            self.episode_rewards.append(reward)
            self.episode_steps.append(steps)
            self.epsilon_history.append(self.agent.epsilon)
            
            if ep % 10 == 0 or ep == 1:
                avg_r = np.mean(self.episode_rewards[-10:])
                print(f"Episode {ep:4d} | Reward: {reward:8.2f} | Steps: {steps:4d} | "
                      f"Avg10: {avg_r:6.2f} | Epsilon: {self.agent.epsilon:.4f}")
                    
        # Save model and replay buffer
        self.save_model()
        self.save_replay()
        self.plot_training_curve()
        print("-" * 50)
        print("Training completed! Model saved to", MODEL_SAVE_PATH)
        
    def save_model(self, path: str = MODEL_SAVE_PATH) -> None:
        """Save model"""
        self.agent.save(path)
        
    def load_model(self, path: str = MODEL_SAVE_PATH) -> bool:
        """Load model, return False if file doesn't exist"""
        if not os.path.exists(path):
            return False
        self.agent.load(path)
        return True
        
    def save_replay(self, path: str = REPLAY_SAVE_PATH) -> None:
        """Save replay buffer"""
        with open(path, 'wb') as f:
            pickle.dump(self.replay_buffer.buffer, f)
            
    def load_replay(self, path: str = REPLAY_SAVE_PATH) -> bool:
        """Load replay buffer"""
        if not os.path.exists(path):
            return False
        with open(path, 'rb') as f:
            self.replay_buffer.buffer = pickle.load(f)
        return True
        
    def plot_training_curve(self, path: str = TRAIN_CURVE_PATH) -> None:
        """Plot training curve: cumulative reward vs episode"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.plot(self.episode_rewards, alpha=0.6, label='Reward')
        if len(self.episode_rewards) >= 10:
            smoothed = np.convolve(self.episode_rewards, np.ones(10)/10, mode='valid')
            plt.plot(range(9, len(self.episode_rewards)), smoothed, 'r-', linewidth=2, label='Smoothed')
        plt.xlabel('Episode')
        plt.ylabel('Cumulative Reward')
        plt.title('Training Reward Curve')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 3, 2)
        plt.plot(self.episode_steps, alpha=0.6)
        plt.xlabel('Episode')
        plt.ylabel('Survival Steps')
        plt.title('AI Survival Time')
        plt.grid(True)
        
        plt.subplot(1, 3, 3)
        plt.plot(self.epsilon_history)
        plt.xlabel('Episode')
        plt.ylabel('Epsilon')
        plt.title('Exploration Rate')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Training curve saved to {path}")
        
    def get_agent(self) -> DQNAgent:
        """获取训练好的 agent"""
        return self.agent
