# -*- coding: utf-8 -*-
"""
CDS524 Reinforcement Learning Course Assignment - Tank Battle Game Core Classes
game_classes.py - Game core classes: Tank, Player, Enemy, Bullet, Game

State space definition: 42-dimensional vector
- Enemy tank coordinates (2 dimensions)
- 10 random bullets coordinates + direction (10 * 4 = 40 dimensions)

Action space definition: 5 discrete actions
- 0: Up, 1: Down, 2: Left, 3: Right, 4: Stop
"""

import pygame
import pygame.math as pgmath
import numpy as np
import random
from typing import List, Tuple, Optional


# ==================== 常量定义 ====================
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
TANK_SIZE = 40
BULLET_SIZE = 8
BULLET_SPEED = 15
TANK_SPEED = 5
INITIAL_LIVES = 3
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_STOP = 4
ACTION_SHOOT = 5
ACTION_NAMES = ["Up", "Down", "Left", "Right", "Stop", "Shoot"]


def point_to_line_distance(px: float, py: float, 
                           x1: float, y1: float, 
                           x2: float, y2: float) -> float:
    """
    Calculate point to line distance (for bullet threat assessment in reward function)
    Line defined by two points (x1,y1) and (x2,y2)
    
    Args:
        px, py: Point coordinates
        x1, y1, x2, y2: Line endpoints
        
    Returns:
        Perpendicular distance from point to line
    """
    if x1 == x2 and y1 == y2:
        return np.sqrt((px - x1)**2 + (py - y1)**2)
    numerator = abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1)
    denominator = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
    return numerator / denominator if denominator > 0 else 0


# ==================== Tank Base Class ====================
class Tank:
    """
    Tank base class: encapsulates tank basic attributes and methods
    Attributes: position, direction, health, size, speed
    Methods: move, shoot, collision detection, health update
    """
    
    def __init__(self, x: float, y: float, direction: int = 0, 
                 color: Tuple[int, int, int] = (0, 0, 0)):
        """
        Args:
            x, y: Initial coordinates
            direction: Direction 0 up 1 down 2 left 3 right
            color: Tank color RGB
        """
        self.x = x
        self.y = y
        self.direction = direction
        self.lives = INITIAL_LIVES
        self.size = TANK_SIZE
        self.speed = TANK_SPEED
        self.color = color
        self.hit_color = (255, 0, 0)  # Red when hit
        self.was_hit = False
        self.hit_timer = 0
        self.alive = True
        
    def get_rect(self) -> pygame.Rect:
        """Get rectangular area for collision detection"""
        return pygame.Rect(self.x, self.y, self.size, self.size)
    
    def move(self, dx: float, dy: float, walls: List['pygame.Rect']) -> bool:
        """
        Move tank, detect wall collision
        
        Args:
            dx, dy: Displacement
            walls: Wall rectangle list
            
        Returns:
            Whether movement was successful
        """
        if not self.alive:
            return False
            
        new_x = max(0, min(SCREEN_WIDTH - self.size, self.x + dx))
        new_y = max(0, min(SCREEN_HEIGHT - self.size, self.y + dy))
        
        test_rect = pygame.Rect(new_x, new_y, self.size, self.size)
        for wall in walls:
            if test_rect.colliderect(wall):
                return False
                
        self.x = new_x
        self.y = new_y
        return True
    
    def move_by_action(self, action: int, walls: List['pygame.Rect'], bullets: List['Bullet'] = None) -> bool:
        """
        Execute movement or shooting based on action space
        action: 0 up 1 down 2 left 3 right 4 stop 5 shoot
        """
        if action == ACTION_SHOOT and bullets is not None:
            self.shoot(bullets)
            return True
            
        dx, dy = 0, 0
        if action == ACTION_UP:
            dy = -self.speed
            self.direction = 0
        elif action == ACTION_DOWN:
            dy = self.speed
            self.direction = 1
        elif action == ACTION_LEFT:
            dx = -self.speed
            self.direction = 2
        elif action == ACTION_RIGHT:
            dx = self.speed
            self.direction = 3
        # action 4 is stop, dx=dy=0
            
        return self.move(dx, dy, walls)
    
    def take_damage(self, amount: int = 1) -> None:
        """Take damage, reduce health"""
        if self.alive:
            self.lives -= amount
            self.was_hit = True
            self.hit_timer = 10
            if self.lives <= 0:
                self.lives = 0
                self.alive = False
    
    def update(self) -> None:
        """Update per frame, handle hit visual effect"""
        if self.hit_timer > 0:
            self.hit_timer -= 1
            if self.hit_timer == 0:
                self.was_hit = False
    
    def draw(self, screen: pygame.Surface) -> None:
        """Draw tank"""
        if not self.alive:
            return
        color = self.hit_color if self.was_hit else self.color
        rect = pygame.Rect(self.x, self.y, self.size, self.size)
        pygame.draw.rect(screen, color, rect)
        pygame.draw.rect(screen, (255, 255, 255), rect, 2)
        
        # Draw barrel direction
        center_x = self.x + self.size // 2
        center_y = self.y + self.size // 2
        barrel_len = self.size // 2
        if self.direction == 0:
            end = (center_x, center_y - barrel_len)
        elif self.direction == 1:
            end = (center_x, center_y + barrel_len)
        elif self.direction == 2:
            end = (center_x - barrel_len, center_y)
        else:
            end = (center_x + barrel_len, center_y)
        pygame.draw.line(screen, (255, 255, 255), (center_x, center_y), end, 3)


# ==================== Bullet Class ====================
class Bullet:
    """
    Bullet class: implements movement, wall collision bounce, tank collision detection
    """
    
    def __init__(self, x: float, y: float, direction: int, 
                 owner: Optional[Tank] = None):
        """
        Args:
            x, y: Initial coordinates (bullet center)
            direction: Direction 0 up 1 down 2 left 3 right
            owner: Shooter (used to exclude self-damage)
        """
        self.x = x
        self.y = y
        self.direction = direction
        self.speed = BULLET_SPEED
        self.size = BULLET_SIZE
        self.owner = owner
        self.active = True
        
    def get_rect(self) -> pygame.Rect:
        half = self.size // 2
        return pygame.Rect(self.x - half, self.y - half, self.size, self.size)
    
    def get_forward_point(self) -> Tuple[float, float]:
        """Get forward point in bullet direction (for point-to-line distance calculation)"""
        dist = 100
        if self.direction == 0:
            return (self.x, self.y - dist)
        elif self.direction == 1:
            return (self.x, self.y + dist)
        elif self.direction == 2:
            return (self.x - dist, self.y)
        else:
            return (self.x + dist, self.y)
    
    def update(self, walls: List[pygame.Rect], tanks: List[Tank]) -> Optional[Tank]:
        """
        Update bullet position, detect collision
        
        Returns:
            Return hit tank if bullet hits tank, otherwise None
        """
        if not self.active:
            return None
            
        dx, dy = 0, 0
        if self.direction == 0:
            dy = -self.speed
        elif self.direction == 1:
            dy = self.speed
        elif self.direction == 2:
            dx = -self.speed
        else:
            dx = self.speed
            
        self.x += dx
        self.y += dy
        
        # Boundary detection, destroy if out of bounds
        if self.x < -20 or self.x > SCREEN_WIDTH + 20 or \
           self.y < -20 or self.y > SCREEN_HEIGHT + 20:
            self.active = False
            return None
            
        # Wall collision bounce
        bullet_rect = self.get_rect()
        for wall in walls:
            if bullet_rect.colliderect(wall):
                # Simple bounce: reverse direction
                if self.direction == 0:
                    self.direction = 1
                elif self.direction == 1:
                    self.direction = 0
                elif self.direction == 2:
                    self.direction = 3
                else:
                    self.direction = 2
                self.x -= dx
                self.y -= dy
                break
                
        # Tank collision detection
        for tank in tanks:
            if tank.alive and tank != self.owner and bullet_rect.colliderect(tank.get_rect()):
                self.active = False
                return tank
                
        return None
    
    def draw(self, screen: pygame.Surface) -> None:
        """Draw bullet"""
        if self.active:
            pygame.draw.circle(screen, (255, 255, 0), (int(self.x), int(self.y)), self.size // 2)


# ==================== Player Tank Subclass ====================
class Player(Tank):
    """
    Player tank: inherits from Tank, handles WSAD movement, SPACE shooting
    Keys: Y start, R restart, ESC quit
    """
    
    def __init__(self, x: float, y: float):
        super().__init__(x, y, direction=0, color=(0, 128, 255))
        
    def shoot(self, bullets: List[Bullet]) -> Optional[Bullet]:
        """Fire bullet"""
        if not self.alive:
            return None
        center_x = self.x + self.size // 2
        center_y = self.y + self.size // 2
        bullet = Bullet(center_x, center_y, self.direction, owner=self)
        bullets.append(bullet)
        return bullet


# ==================== Enemy AI Tank Subclass ====================
class Enemy(Tank):
    """
    Enemy tank: controlled by DQN agent
    Action space: up, down, left, right, stop 5 discrete actions
    """
    
    def __init__(self, x: float, y: float):
        super().__init__(x, y, direction=0, color=(255, 0, 0))
        
    def shoot(self, bullets: List[Bullet]) -> Optional[Bullet]:
        """AI optional shooting behavior (current version AI mainly avoids bullets)"""
        if not self.alive:
            return None
        center_x = self.x + self.size // 2
        center_y = self.y + self.size // 2
        bullet = Bullet(center_x, center_y, self.direction, owner=self)
        bullets.append(bullet)
        return bullet


# ==================== Game Core Management Class ====================
class Game:
    """
    Game core management class: manages initialization, start, run, end, restart
    Responsible for rendering, object updates, collision detection, state retrieval, reward display
    """
    
    def __init__(self, screen: Optional[pygame.Surface] = None):
        """
        Args:
            screen: Pygame window Surface, can be None for Colab without display
        """
        self.screen = screen
        self.clock = pygame.time.Clock()
        self.fps = 60
        
        # Game objects
        self.player: Optional[Player] = None
        self.enemy: Optional[Enemy] = None
        self.bullets: List[Bullet] = []
        self.walls: List[pygame.Rect] = []
        
        # Game state
        self.running = False
        self.started = False
        self.game_over = False
        self.winner: Optional[str] = None
        
        # Reward and statistics (for DQN training)
        self.current_reward = 0.0
        self.cumulative_reward = 0.0
        self.step_count = 0
        self.last_enemy_action = ACTION_STOP
        
        # Create walls (simple boundary obstacles)
        self._create_walls()
        
    def _create_walls(self) -> None:
        """Create wall obstacles in map (scattered layout, ensure tanks can move freely)"""
        self.walls = []
        # Scattered obstacles, ensure tanks have enough movement space
        self.walls.append(pygame.Rect(200, 200, 60, 60))    # Top left
        self.walls.append(pygame.Rect(540, 200, 60, 60))    # Top right
        self.walls.append(pygame.Rect(200, 540, 60, 60))    # Bottom left
        self.walls.append(pygame.Rect(540, 540, 60, 60))    # Bottom right
        # Small obstacles in middle, add tactical choices but don't block main channels
        self.walls.append(pygame.Rect(380, 300, 40, 40))    # Middle top
        self.walls.append(pygame.Rect(380, 460, 40, 40))    # Middle bottom
        
    def reset(self) -> None:
        """Reset game state, for new round or training episode"""
        self.bullets = []
        # Adjust initial positions, ensure tanks don't spawn near obstacles
        self.player = Player(150, 400)
        self.enemy = Enemy(650, 400)
        self.running = True
        self.started = True
        self.game_over = False
        self.winner = None
        self.current_reward = 0.0
        self.cumulative_reward = 0.0
        self.step_count = 0
        self.last_enemy_action = ACTION_STOP
        
    def get_state(self) -> np.ndarray:
        """
        Get 42-dimensional state vector for DQN
        Contains: player tank coordinates (2) + 10 bullets coordinates + direction (40)
        Fill with zeros if less than 10 bullets
        """
        state = np.zeros(42, dtype=np.float32)
        
        if self.player and self.player.alive:
            # 归一化坐标到 [0,1] - 包含玩家位置
            state[0] = self.player.x / SCREEN_WIDTH
            state[1] = self.player.y / SCREEN_HEIGHT
            
        # 收集对敌方有威胁的子弹（玩家发射的）
        threat_bullets = [b for b in self.bullets if b.active and b.owner == self.player]
        # 若不足10个，随机采样或填充
        for i in range(10):
            if i < len(threat_bullets):
                b = threat_bullets[i]
                state[2 + i*4] = b.x / SCREEN_WIDTH
                state[2 + i*4 + 1] = b.y / SCREEN_HEIGHT
                state[2 + i*4 + 2] = b.direction / 4.0
                state[2 + i*4 + 3] = 1.0  # 存在标志
            else:
                # 随机填充一些历史子弹位置（若没有足够子弹）
                state[2 + i*4] = 0
                state[2 + i*4 + 1] = 0
                state[2 + i*4 + 2] = 0
                state[2 + i*4 + 3] = 0
                
        return state
    
    def compute_reward(self, enemy: Enemy, action: int) -> float:
        """
        Optimized reward function: encourage active attack and strategic movement
        """
        reward = 0.0
        
        if not enemy.alive:
            return reward
            
        # 1. Survival reward (base +1)
        reward += 1.0
        
        # 2. Reward for maintaining safe distance from bullets
        center_x = enemy.x + enemy.size / 2
        center_y = enemy.y + enemy.size / 2
        min_dist = float('inf')
        in_danger_zone = False
        
        for bullet in self.bullets:
            if not bullet.active or bullet.owner == enemy:
                continue
            if bullet.owner != self.player:
                continue
            # Distance from point to bullet trajectory
            x2, y2 = bullet.get_forward_point()
            dist = point_to_line_distance(center_x, center_y, 
                                         bullet.x, bullet.y, x2, y2)
            min_dist = min(min_dist, dist)
            
            # Check if in bullet forward direction and too close
            if dist < enemy.size:
                in_danger_zone = True
                
        if min_dist != float('inf'):
            if min_dist > enemy.size * 2:
                reward += 0.5  # Safe distance reward
            elif in_danger_zone:
                reward -= 2.0  # Penalty for being in bullet path and too close
        
        # 3. Active attack reward: approach enemy and face enemy
        if self.player and self.player.alive:
            player_center_x = self.player.x + self.player.size / 2
            player_center_y = self.player.y + self.player.size / 2
            dist_to_player = np.sqrt((center_x - player_center_x)**2 + (center_y - player_center_y)**2)
            
            # Higher reward when closer to enemy (but not too close to avoid being hit)
            if dist_to_player < 300 and dist_to_player > 100:
                reward += 2.0  # Higher reward at medium distance
            elif dist_to_player <= 100:
                reward += 1.0  # Still reward at close range, but reduced
            else:
                reward -= 0.5  # Penalty for too far, encourage approach
            
            # Face enemy reward: if barrel faces enemy
            dx = player_center_x - center_x
            dy = player_center_y - center_y
            angle_to_player = np.arctan2(dy, dx) * 180 / np.pi
            
            # Convert direction to angle (0 up=90deg, 1 down=-90deg, 2 left=180deg, 3 right=0deg)
            direction_angles = {0: 90, 1: -90, 2: 180, 3: 0}
            current_angle = direction_angles.get(enemy.direction, 0)
            
            # Reward if roughly facing enemy
            angle_diff = abs(angle_to_player - current_angle)
            if angle_diff < 45 or angle_diff > 315:
                reward += 1.0
        
        # 4. Movement reward: encourage AI to move instead of staying still
        if action != ACTION_STOP:
            reward += 0.2  # Increase movement reward
        else:
            reward -= 0.3  # Penalty for staying still
        
        # 5. Shooting reward: encourage AI to actively shoot
        if action == ACTION_SHOOT:
            reward += 1.0  # Increase shooting reward
        
        # 6. Penalty for being near map edge
        map_center_x = SCREEN_WIDTH / 2
        map_center_y = SCREEN_HEIGHT / 2
        dist_to_center = np.sqrt((center_x - map_center_x)**2 + (center_y - map_center_y)**2)
        if dist_to_center > 350:
            reward -= 3.0  # Increase edge penalty
            
        return reward
    
    def step(self, enemy_action: int, bullets: List[Bullet] = None) -> Tuple[np.ndarray, float, bool]:
        """
        Execute one step of game logic (training mode)
        
        Args:
            enemy_action: Enemy tank action 0-5
            bullets: Bullet list (for shooting action)
            
        Returns:
            (next_state, reward, done)
        """
        self.last_enemy_action = enemy_action
        
        # Enemy movement or shooting
        if self.enemy and self.enemy.alive:
            self.enemy.move_by_action(enemy_action, self.walls, bullets)
            
        # Update bullets
        for bullet in self.bullets:
            hit_tank = bullet.update(self.walls, [self.player, self.enemy])
            if hit_tank:
                hit_tank.take_damage(1)
                if hit_tank == self.enemy:
                    self.current_reward = -2.0  # Penalty for being hit
                    
        # Update tanks
        if self.player:
            self.player.update()
        if self.enemy:
            self.enemy.update()
            
        # Calculate reward
        if self.enemy and self.enemy.alive:
            self.current_reward = self.compute_reward(self.enemy, enemy_action)
        else:
            self.current_reward = 0.0
            
        self.cumulative_reward += self.current_reward
        self.step_count += 1
        
        # Check game over
        done = False
        if self.enemy and not self.enemy.alive:
            done = True
            self.winner = "player"
            self.game_over = True
        if self.player and not self.player.alive:
            done = True
            self.winner = "enemy"
            self.game_over = True
            
        next_state = self.get_state()
        return next_state, self.current_reward, done
    
    def handle_player_input(self, keys) -> bool:
        """
        Handle player key input
        
        Returns:
            Whether exit was triggered
        """
        if not self.player or not self.player.alive:
            return False
            
        dx, dy = 0, 0
        # Support multiple key sets: WASD / Arrow keys / Numpad / IJKL
        if (
            keys[pygame.K_w]
            or keys[pygame.K_UP]
            or keys[pygame.K_KP8]
            or keys[pygame.K_i]
        ):
            dy = -self.player.speed
            self.player.direction = 0
        if (
            keys[pygame.K_s]
            or keys[pygame.K_DOWN]
            or keys[pygame.K_KP2]
            or keys[pygame.K_k]
        ):
            dy = self.player.speed
            self.player.direction = 1
        if (
            keys[pygame.K_a]
            or keys[pygame.K_LEFT]
            or keys[pygame.K_KP4]
            or keys[pygame.K_j]
        ):
            dx = -self.player.speed
            self.player.direction = 2
        if (
            keys[pygame.K_d]
            or keys[pygame.K_RIGHT]
            or keys[pygame.K_KP6]
            or keys[pygame.K_l]
        ):
            dx = self.player.speed
            self.player.direction = 3
            
        self.player.move(dx, dy, self.walls)
        return False
        
    def handle_player_shoot(self) -> None:
        """Handle player shooting (called per frame to avoid rapid fire)"""
        if self.player and self.player.alive:
            self.player.shoot(self.bullets)
            
    def update_bullets(self) -> None:
        """Update bullets (battle mode, no reward calculation)"""
        for bullet in self.bullets:
            hit_tank = bullet.update(self.walls, [self.player, self.enemy])
            if hit_tank:
                hit_tank.take_damage(1)
                if hit_tank == self.enemy:
                    self.current_reward = -2.0
                    
    def draw(self) -> None:
        """Render game screen"""
        if not self.screen:
            return
            
        self.screen.fill((34, 34, 34))
        
        # Draw walls
        for wall in self.walls:
            pygame.draw.rect(self.screen, (100, 100, 100), wall)
            pygame.draw.rect(self.screen, (150, 150, 150), wall, 2)
            
        # Draw bullets
        for bullet in self.bullets:
            bullet.draw(self.screen)
            
        # Draw tanks
        if self.player:
            self.player.draw(self.screen)
        if self.enemy:
            self.enemy.draw(self.screen)
            
        pygame.display.flip()
