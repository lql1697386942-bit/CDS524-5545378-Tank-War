# -*- coding: utf-8 -*-
"""
CDS524 强化学习课程作业 - 坦克大战 DQN 单文件版（Google Colab 可直接运行）

========== 环境配置说明 ==========
【Google Colab 运行】
1. 新建 Colab Notebook
2. 第一个单元格执行库安装：
   !pip install pygame torch numpy matplotlib pyvirtualdisplay
3. 若 Colab 无显示设备，设置 USE_HEADLESS = True，仅输出训练日志
4. 复制本文件全部内容到新单元格运行

【本地 Python 运行】
1. pip install pygame torch numpy matplotlib
2. python colab_tank_dqn.py

【模式切换】
- MODE = "train"：训练模式，300轮，保存模型
- MODE = "play"：对战模式，需先训练生成 dqn_tank_model.pth
"""

# ==================== 第1步：库安装（Colab 需先执行） ====================
# 在 Colab 中取消下面注释并运行：
# !pip install pygame torch numpy matplotlib pyvirtualdisplay -q

import os
import sys

# Colab 检测与虚拟显示
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# 无显示时使用 dummy 驱动
USE_HEADLESS = False  # Colab 无窗口时设为 True

if IN_COLAB and USE_HEADLESS:
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
elif IN_COLAB:
    try:
        from pyvirtualdisplay import Display
        Display(visible=0, size=(800, 800)).start()
    except ImportError:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'

# ==================== 导入 ====================
import pygame
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import pickle
from collections import deque
from typing import List, Tuple, Optional

# ==================== 常量 ====================
SCREEN_WIDTH, SCREEN_HEIGHT = 800, 800
TANK_SIZE, BULLET_SIZE = 40, 8
BULLET_SPEED, TANK_SPEED = 15, 5
INITIAL_LIVES = 3
ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_STOP = 0, 1, 2, 3, 4
ACTION_NAMES = ["上", "下", "左", "右", "停止"]
STATE_DIM, NUM_ACTIONS = 42, 5

# 训练参数
TRAIN_EPISODES = 300
LR, GAMMA, BATCH_SIZE = 0.001, 0.95, 32
EPSILON_INIT, EPSILON_MIN, EPSILON_DECAY = 1.0, 0.01, 0.995
MODEL_PATH, REPLAY_PATH, CURVE_PATH = "dqn_tank_model.pth", "replay_buffer.pkl", "training_curve.png"

MODE = "train"  # "train" | "play"


def point_to_line_distance(px, py, x1, y1, x2, y2):
    """点到直线距离"""
    if x1 == x2 and y1 == y2:
        return np.sqrt((px - x1)**2 + (py - y1)**2)
    n = abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1)
    d = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
    return n / d if d > 0 else 0


# ==================== Tank ====================
class Tank:
    def __init__(self, x, y, direction=0, color=(0, 0, 0)):
        self.x, self.y = x, y
        self.direction = direction
        self.lives = INITIAL_LIVES
        self.size, self.speed = TANK_SIZE, TANK_SPEED
        self.color, self.hit_color = color, (255, 0, 0)
        self.was_hit, self.hit_timer, self.alive = False, 0, True

    def get_rect(self):
        return pygame.Rect(self.x, self.y, self.size, self.size)

    def move(self, dx, dy, walls):
        if not self.alive:
            return False
        new_x = max(0, min(SCREEN_WIDTH - self.size, self.x + dx))
        new_y = max(0, min(SCREEN_HEIGHT - self.size, self.y + dy))
        test = pygame.Rect(new_x, new_y, self.size, self.size)
        for w in walls:
            if test.colliderect(w):
                return False
        self.x, self.y = new_x, new_y
        return True

    def move_by_action(self, action, walls):
        dx = dy = 0
        if action == ACTION_UP: dy, self.direction = -self.speed, 0
        elif action == ACTION_DOWN: dy, self.direction = self.speed, 1
        elif action == ACTION_LEFT: dx, self.direction = -self.speed, 2
        elif action == ACTION_RIGHT: dx, self.direction = self.speed, 3
        return self.move(dx, dy, walls)

    def take_damage(self, amount=1):
        if self.alive:
            self.lives -= amount
            self.was_hit, self.hit_timer = True, 10
            if self.lives <= 0:
                self.lives, self.alive = 0, False

    def update(self):
        if self.hit_timer > 0:
            self.hit_timer -= 1
            if self.hit_timer == 0:
                self.was_hit = False

    def draw(self, screen):
        if not self.alive:
            return
        c = self.hit_color if self.was_hit else self.color
        r = pygame.Rect(self.x, self.y, self.size, self.size)
        pygame.draw.rect(screen, c, r)
        pygame.draw.rect(screen, (255, 255, 255), r, 2)
        cx, cy = self.x + self.size // 2, self.y + self.size // 2
        bl = self.size // 2
        ends = [(cx, cy - bl), (cx, cy + bl), (cx - bl, cy), (cx + bl, cy)]
        pygame.draw.line(screen, (255, 255, 255), (cx, cy), ends[self.direction], 3)


# ==================== Bullet ====================
class Bullet:
    def __init__(self, x, y, direction, owner=None):
        self.x, self.y = x, y
        self.direction = direction
        self.speed, self.size = BULLET_SPEED, BULLET_SIZE
        self.owner, self.active = owner, True

    def get_rect(self):
        h = self.size // 2
        return pygame.Rect(self.x - h, self.y - h, self.size, self.size)

    def get_forward_point(self):
        d = 100
        dirs = [(self.x, self.y - d), (self.x, self.y + d), (self.x - d, self.y), (self.x + d, self.y)]
        return dirs[self.direction]

    def update(self, walls, tanks):
        if not self.active:
            return None
        dx = dy = 0
        if self.direction == 0: dy = -self.speed
        elif self.direction == 1: dy = self.speed
        elif self.direction == 2: dx = -self.speed
        else: dx = self.speed
        self.x += dx
        self.y += dy
        if self.x < -20 or self.x > SCREEN_WIDTH + 20 or self.y < -20 or self.y > SCREEN_HEIGHT + 20:
            self.active = False
            return None
        br = self.get_rect()
        for w in walls:
            if br.colliderect(w):
                self.direction = {0: 1, 1: 0, 2: 3, 3: 2}[self.direction]
                self.x -= dx
                self.y -= dy
                break
        for t in tanks:
            if t.alive and t != self.owner and br.colliderect(t.get_rect()):
                self.active = False
                return t
        return None

    def draw(self, screen):
        if self.active:
            pygame.draw.circle(screen, (255, 255, 0), (int(self.x), int(self.y)), self.size // 2)


# ==================== Player / Enemy ====================
class Player(Tank):
    def __init__(self, x, y):
        super().__init__(x, y, 0, (0, 128, 255))

    def shoot(self, bullets):
        if not self.alive:
            return None
        b = Bullet(self.x + self.size // 2, self.y + self.size // 2, self.direction, self)
        bullets.append(b)
        return b


class Enemy(Tank):
    def __init__(self, x, y):
        super().__init__(x, y, 0, (128, 128, 128))


# ==================== Game ====================
class Game:
    def __init__(self, screen=None):
        self.screen = screen
        self.player = self.enemy = None
        self.bullets = []
        # 在地图中央使用“环形 + 对角”障碍布局
        self.walls = [
            pygame.Rect(300, 300, 60, 60),   # 左上角块
            pygame.Rect(440, 300, 60, 60),   # 右上角块
            pygame.Rect(300, 440, 60, 60),   # 左下角块
            pygame.Rect(440, 440, 60, 60),   # 右下角块
            pygame.Rect(260, 260, 40, 160),  # 左上-中部长条
            pygame.Rect(500, 440, 40, 160),  # 右下-中部长条
        ]
        self.running = self.started = self.game_over = False
        self.winner = None
        self.current_reward = self.cumulative_reward = self.step_count = 0
        self.last_enemy_action = ACTION_STOP

    def reset(self):
        self.bullets = []
        self.player = Player(100, 100)
        self.enemy = Enemy(SCREEN_WIDTH - 140, SCREEN_HEIGHT - 140)
        self.running = self.started = True
        self.game_over = False
        self.winner = None
        self.current_reward = self.cumulative_reward = self.step_count = 0
        self.last_enemy_action = ACTION_STOP

    def get_state(self):
        s = np.zeros(42, dtype=np.float32)
        if self.enemy and self.enemy.alive:
            s[0], s[1] = self.enemy.x / SCREEN_WIDTH, self.enemy.y / SCREEN_HEIGHT
        threat = [b for b in self.bullets if b.active and b.owner == self.player]
        for i in range(10):
            if i < len(threat):
                b = threat[i]
                s[2 + i * 4:2 + i * 4 + 4] = b.x / SCREEN_WIDTH, b.y / SCREEN_HEIGHT, b.direction / 4.0, 1.0
        return s

    def compute_reward(self, enemy, action):
        if not enemy.alive:
            return 0
        r = 1.0
        cx, cy = enemy.x + enemy.size / 2, enemy.y + enemy.size / 2
        min_d, in_danger = float('inf'), False
        for b in self.bullets:
            if not b.active or b.owner == enemy or b.owner != self.player:
                continue
            x2, y2 = b.get_forward_point()
            d = point_to_line_distance(cx, cy, b.x, b.y, x2, y2)
            min_d = min(min_d, d)
            if d < enemy.size:
                in_danger = True
        if min_d != float('inf'):
            if min_d > enemy.size * 2:
                r += 0.5
            elif in_danger:
                r -= 2.0
        dc = np.sqrt((cx - SCREEN_WIDTH / 2)**2 + (cy - SCREEN_HEIGHT / 2)**2)
        if dc > 350:
            r -= 2.0
        return r

    def step(self, action):
        self.last_enemy_action = action
        if self.enemy and self.enemy.alive:
            self.enemy.move_by_action(action, self.walls)
        for b in self.bullets:
            ht = b.update(self.walls, [self.player, self.enemy])
            if ht:
                ht.take_damage(1)
                if ht == self.enemy:
                    self.current_reward = -2.0
        if self.player:
            self.player.update()
        if self.enemy:
            self.enemy.update()
        self.current_reward = self.compute_reward(self.enemy, action) if (self.enemy and self.enemy.alive) else 0
        self.cumulative_reward += self.current_reward
        self.step_count += 1
        done = False
        if self.enemy and not self.enemy.alive:
            done, self.winner, self.game_over = True, "player", True
        if self.player and not self.player.alive:
            done, self.winner, self.game_over = True, "enemy", True
        return self.get_state(), self.current_reward, done

    def handle_player_input(self, keys):
        if not self.player or not self.player.alive:
            return
        dx = dy = 0
        if keys[pygame.K_w]: dy, self.player.direction = -self.player.speed, 0
        if keys[pygame.K_s]: dy, self.player.direction = self.player.speed, 1
        if keys[pygame.K_a]: dx, self.player.direction = -self.player.speed, 2
        if keys[pygame.K_d]: dx, self.player.direction = self.player.speed, 3
        self.player.move(dx, dy, self.walls)

    def handle_player_shoot(self):
        if self.player and self.player.alive:
            self.player.shoot(self.bullets)

    def update_bullets(self):
        for b in self.bullets:
            ht = b.update(self.walls, [self.player, self.enemy])
            if ht:
                ht.take_damage(1)

    def draw(self):
        if not self.screen:
            return
        self.screen.fill((34, 34, 34))
        for w in self.walls:
            pygame.draw.rect(self.screen, (100, 100, 100), w)
            pygame.draw.rect(self.screen, (150, 150, 150), w, 2)
        for b in self.bullets:
            b.draw(self.screen)
        if self.player:
            self.player.draw(self.screen)
        if self.enemy:
            self.enemy.draw(self.screen)
        pygame.display.flip()


# ==================== DQN ====================
class ReplayBuffer:
    def __init__(self, cap=10000):
        self.buffer = deque(maxlen=cap)

    def push(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))

    def sample(self, n):
        batch = random.sample(self.buffer, min(n, len(self.buffer)))
        return (torch.FloatTensor(np.array([e[0] for e in batch])),
                torch.LongTensor([e[1] for e in batch]),
                torch.FloatTensor([e[2] for e in batch]),
                torch.FloatTensor(np.array([e[3] for e in batch])),
                torch.FloatTensor([e[4] for e in batch]))

    def __len__(self):
        return len(self.buffer)


class DQNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, NUM_ACTIONS))

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = DQNNet().to(self.dev)
        self.target = DQNNet().to(self.dev)
        self.target.load_state_dict(self.policy.state_dict())
        self.opt = optim.Adam(self.policy.parameters(), lr=LR)
        self.epsilon = EPSILON_INIT
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY
        self.gamma = GAMMA

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, NUM_ACTIONS - 1)
        with torch.no_grad():
            q = self.policy(torch.FloatTensor(state).unsqueeze(0).to(self.dev))
            return q.argmax(1).item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train_step(self, buf, batch_size):
        if len(buf) < batch_size:
            return 0
        s, a, r, ns, d = buf.sample(batch_size)
        s, a, r, ns, d = s.to(self.dev), a.to(self.dev), r.to(self.dev), ns.to(self.dev), d.to(self.dev)
        cur = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            tgt = r + self.gamma * self.target(ns).max(1)[0] * (1 - d)
        loss = nn.MSELoss()(cur, tgt)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.opt.step()
        return loss.item()

    def update_target(self):
        self.target.load_state_dict(self.policy.state_dict())

    def save(self, path):
        torch.save({'policy': self.policy.state_dict(), 'target': self.target.state_dict(), 'epsilon': self.epsilon}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.dev)
        self.policy.load_state_dict(ck['policy'])
        self.target.load_state_dict(ck['target'])
        if 'epsilon' in ck:
            self.epsilon = ck['epsilon']


# ==================== Trainer ====================
class Trainer:
    def __init__(self, screen=None):
        self.screen = screen
        self.agent = DQNAgent()
        self.buf = ReplayBuffer(10000)
        self.game = Game(screen)
        self.rewards, self.steps, self.eps_hist = [], [], []
        self.shoot_cd, self.move_t = 0, 0

    def _auto_player(self):
        if not self.game.player or not self.game.player.alive:
            return
        self.shoot_cd -= 1
        if self.shoot_cd <= 0:
            self.game.handle_player_shoot()
            self.shoot_cd = 30
        self.move_t += 1
        if self.move_t >= 5 and self.game.enemy and self.game.enemy.alive:
            self.move_t = 0
            p, e = self.game.player, self.game.enemy
            dx = dy = 0
            if p.x < e.x - 50: dx, p.direction = p.speed, 3
            elif p.x > e.x + 50: dx, p.direction = -p.speed, 2
            if p.y < e.y - 50: dy, p.direction = p.speed, 1
            elif p.y > e.y + 50: dy, p.direction = -p.speed, 0
            p.move(dx, dy, self.game.walls)

    def run_episode(self, ep, render=True):
        self.game.reset()
        state = self.game.get_state()
        total_r, steps = 0, 0
        while self.game.running and self.game.enemy and self.game.enemy.alive:
            action = self.agent.select_action(state, True)
            self._auto_player()
            ns, r, done = self.game.step(action)
            self.buf.push(state, action, r, ns, done)
            self.agent.train_step(self.buf, BATCH_SIZE)
            state, total_r, steps = ns, total_r + r, steps + 1
            if render and self.screen:
                self.game.draw()
                f = pygame.font.Font(None, 24)
                t = f.render(f"Ep: {ep} | Step: {steps} | R: {total_r:.1f} | ε: {self.agent.epsilon:.3f}", True, (255, 255, 255))
                self.screen.blit(t, (10, 10))
                pygame.display.flip()
                pygame.time.delay(16)
            if done or steps >= 500:
                break
        self.agent.decay_epsilon()
        if ep % 10 == 0:
            self.agent.update_target()
        return total_r, steps

    def train(self, render=True):
        print(f"训练 {TRAIN_EPISODES} 轮, lr={LR}, γ={GAMMA}, batch={BATCH_SIZE}")
        print("-" * 50)
        for ep in range(1, TRAIN_EPISODES + 1):
            r, s = self.run_episode(ep, render)
            self.rewards.append(r)
            self.steps.append(s)
            self.eps_hist.append(self.agent.epsilon)
            if ep % 10 == 0 or ep == 1:
                avg = np.mean(self.rewards[-10:])
                print(f"Ep {ep:4d} | R: {r:8.2f} | Steps: {s:4d} | Avg10: {avg:6.2f} | ε: {self.agent.epsilon:.4f}")
        self.agent.save(MODEL_PATH)
        with open(REPLAY_PATH, 'wb') as f:
            pickle.dump(self.buf.buffer, f)
        # 训练曲线
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.plot(self.rewards, alpha=0.6)
        if len(self.rewards) >= 10:
            sm = np.convolve(self.rewards, np.ones(10) / 10, mode='valid')
            plt.plot(range(9, len(self.rewards)), sm, 'r-', lw=2)
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('Training Curve')
        plt.grid(True)
        plt.subplot(1, 3, 2)
        plt.plot(self.steps)
        plt.xlabel('Episode')
        plt.ylabel('Survival Steps')
        plt.grid(True)
        plt.subplot(1, 3, 3)
        plt.plot(self.eps_hist)
        plt.xlabel('Episode')
        plt.ylabel('Epsilon')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(CURVE_PATH, dpi=150)
        plt.close()
        print(f"模型: {MODEL_PATH}, 曲线: {CURVE_PATH}")


# ==================== 主程序 ====================
def main():
    pygame.init()
    if MODE == "train":
        try:
            screen = pygame.display.set_mode((800, 800))
            pygame.display.set_caption("CDS524 坦克大战 - 训练")
        except pygame.error:
            os.environ['SDL_VIDEODRIVER'] = 'dummy'
            pygame.display.set_mode((1, 1))
            screen = None
        t = Trainer(screen)
        t.train(render=(screen is not None))
        pygame.quit()
    else:
        try:
            screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("CDS524 坦克大战 - 对战")
        except pygame.error:
            print("对战模式需要图形界面，请在本地运行")
            return
        agent = DQNAgent()
        if os.path.exists(MODEL_PATH):
            agent.load(MODEL_PATH)
            agent.epsilon = 0
            print("已加载模型")
        else:
            print("未找到模型，请先训练")
        game = Game(screen)
        clock = pygame.time.Clock()
        state_ui, shoot_cd, ai_t = "start", 0, 0
        running = True
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    running = False
                    break
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_y and state_ui == "start":
                        state_ui, game.started = "battle", True
                        game.reset()
                    if e.key == pygame.K_r:
                        if state_ui == "end":
                            state_ui, game.started = "battle", True
                        game.reset()
                    if e.key == pygame.K_SPACE and state_ui == "battle" and shoot_cd <= 0:
                        game.handle_player_shoot()
                        shoot_cd = 20
            if not running:
                break
            if state_ui == "battle":
                game.handle_player_input(pygame.key.get_pressed())
                ai_t += 1
                if ai_t >= 3 and game.enemy and game.enemy.alive:
                    ai_t = 0
                    game.enemy.move_by_action(agent.select_action(game.get_state(), False), game.walls)
                game.update_bullets()
                if game.player:
                    game.player.update()
                if game.enemy:
                    game.enemy.update()
                if (game.player and not game.player.alive) or (game.enemy and not game.enemy.alive):
                    game.game_over = True
                    game.winner = "enemy" if (game.player and not game.player.alive) else "player"
                if game.game_over:
                    state_ui = "end"
            screen.fill((34, 34, 34))
            if state_ui == "start":
                f = pygame.font.Font(None, 48)
                screen.blit(f.render("CDS524 坦克大战", True, (255, 200, 100)), (250, 200))
                screen.blit(f.render("按 Y 开始", True, (100, 255, 100)), (300, 350))
                screen.blit(pygame.font.Font(None, 28).render("WASD移动 SPACE射击 R重启 ESC退出", True, (200, 200, 200)), (200, 450))
            elif state_ui == "battle":
                game.draw()
                f = pygame.font.Font(None, 24)
                if game.player:
                    screen.blit(f.render(f"玩家: {game.player.lives}", True, (100, 200, 255)), (10, 10))
                if game.enemy:
                    screen.blit(f.render(f"敌方: {game.enemy.lives}", True, (200, 200, 200)), (10, 35))
            else:
                game.draw()
                overlay = pygame.Surface((800, 800))
                overlay.set_alpha(180)
                overlay.fill((0, 0, 0))
                screen.blit(overlay, (0, 0))
                txt = "你赢了!" if game.winner == "player" else "AI赢了!"
                screen.blit(pygame.font.Font(None, 72).render(txt, True, (255, 200, 100)), (280, 320))
                screen.blit(pygame.font.Font(None, 36).render("R重启 ESC退出", True, (200, 200, 200)), (300, 420))
            pygame.display.flip()
            clock.tick(60)
            shoot_cd = max(0, shoot_cd - 1)
        pygame.quit()


if __name__ == "__main__":
    main()
