# -*- coding: utf-8 -*-
"""
CDS524 Reinforcement Learning Course Assignment - Tank Battle Main Entry
main.py - One-click launch for training/battle mode, three screens (start/battle/end)

Usage:
- Training mode: MODE = "train", automatically execute training and save model
- Battle mode: MODE = "play", load model and player vs AI battle

Colab environment: Need to install pyvirtualdisplay, or use headless training (logs only)
Local environment: Run directly with full UI
"""

import os
import sys
import pygame
from game_classes import ACTION_NAMES

# ==================== Environment Detection & Colab Adaptation ====================
def setup_colab_display():
    """
    Google Colab virtual display adaptation
    If running in Colab without display device, try using pyvirtualdisplay
    """
    try:
        from google.colab import drive
        IN_COLAB = True
    except ImportError:
        IN_COLAB = False
        
    if IN_COLAB:
        try:
            from pyvirtualdisplay import Display
            display = Display(visible=0, size=(800, 800))
            display.start()
            print("Colab: Virtual display started")
        except ImportError:
            print("Colab: pyvirtualdisplay not installed, using headless mode (no UI)")
            os.environ['SDL_VIDEODRIVER'] = 'dummy'
    return


# ==================== Mode Switching ====================
# Change this variable to switch mode: "train" for training | "play" for battle
# First run with "train" to train the model, then change to "play" for battle
MODE = "play"

# Set to True when running in Colab, skip Pygame window initialization
USE_COLAB_HEADLESS = True


def main():
    """Main program entry"""
    # Check if running in Colab
    try:
        import google.colab
        in_colab = True
    except ImportError:
        in_colab = False
        
    if in_colab:
        setup_colab_display()
        # In Colab, can set to headless to output training logs only
        if USE_COLAB_HEADLESS:
            run_headless_train()
            return
            
    # Local or Colab with display
    if MODE == "train":
        run_train_mode()
    else:
        run_play_mode()


def run_headless_train():
    """Colab headless training: no UI, only print logs and save model"""
    import pygame
    pygame.init()
    # Use dummy driver to avoid display
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    try:
        pygame.display.set_mode((1, 1))
    except Exception:
        pass
        
    from trainer import Trainer, TRAIN_EPISODES
    trainer = Trainer(screen=None, episodes=TRAIN_EPISODES)
    trainer.train(render=False)
    print("Training completed, model saved")


def run_train_mode():
    """Training mode: run Trainer, save model"""
    import pygame
    pygame.init()
    
    try:
        screen = pygame.display.set_mode((800, 800))
        pygame.display.set_caption("CDS524 Tank Battle - Training Mode")
    except pygame.error as e:
        print(f"Cannot create window: {e}, using headless mode")
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        pygame.display.set_mode((1, 1))
        screen = None
        
    from trainer import Trainer, TRAIN_EPISODES
    trainer = Trainer(screen=screen, episodes=TRAIN_EPISODES)
    trainer.train(render=(screen is not None))
    
    pygame.quit()


def run_play_mode():
    """Battle mode: load model, player vs AI battle"""
    import pygame
    from game_classes import Game, SCREEN_WIDTH, SCREEN_HEIGHT, ACTION_NAMES
    from dqn_model import DQNAgent, STATE_DIM
    
    pygame.init()
    
    try:
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("CDS524 Tank Battle - Battle Mode")
    except pygame.error as e:
        print(f"Cannot create window: {e}")
        print("Battle mode requires graphical interface, please run locally")
        return
        
    clock = pygame.time.Clock()
    game = Game(screen=screen)
    
    # Load DQN model
    agent = DQNAgent(state_dim=STATE_DIM, action_dim=6)
    model_path = "dqn_tank_model.pth"
    if os.path.exists(model_path):
        agent.load(model_path)
        agent.epsilon = 0.0  # No exploration during battle
        print("Trained model loaded")
    else:
        print("Model file not found, AI will act randomly. Please run training mode first.")
        
    # Game state
    screen_state = "start"  # start | battle | end
    game.started = False
    player_shoot_cooldown = 0
    ai_action_interval = 3
    ai_timer = 0
    
    running = True
    start_frames = 0  # Auto timer on start screen, timeout to enter battle
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN:
                print("KEYDOWN:", event.key)
                if event.key == pygame.K_ESCAPE:
                    running = False
                    break
                # Allow multiple key presses on start screen for different keyboard layouts/input methods
                if screen_state == "start" and event.key in (
                    pygame.K_y,         # Y key
                    pygame.K_z,         # Some keyboard layouts send physical Y as Z
                    pygame.K_RETURN,    # Enter
                    pygame.K_SPACE,     # Space
                ):
                    print("Start screen received start key, switching to battle")
                    screen_state = "battle"
                    game.reset()
                    game.started = True
                if event.key == pygame.K_r:
                    if screen_state == "end":
                        screen_state = "battle"
                        game.reset()
                        game.started = True
                    elif screen_state == "battle":
                        game.reset()
                if event.key == pygame.K_SPACE and screen_state == "battle":
                    if player_shoot_cooldown <= 0:
                        game.handle_player_shoot()
                        player_shoot_cooldown = 20
                        
        if not running:
            break
            
        # Continuous key detection
        keys = pygame.key.get_pressed()
        # Also detect common keys on start screen to prevent KEYDOWN not triggering with certain input methods
        if screen_state == "start" and (
            keys[pygame.K_y]
            or keys[pygame.K_z]
            or keys[pygame.K_SPACE]
            or keys[pygame.K_RETURN]
        ):
            print("Start screen detected key press (polling), switching to battle")
            screen_state = "battle"
            game.reset()
            game.started = True
        # If start screen stays for more than ~2 seconds, auto enter battle to avoid key issues preventing start
        if screen_state == "start":
            start_frames += 1
            if start_frames > 120:  # About 120 frames ~= 2 seconds
                print("Start screen timeout, auto switch to battle")
                screen_state = "battle"
                game.reset()
                game.started = True
        if screen_state == "battle":
            game.handle_player_input(keys)
            
        # Drawing
        screen.fill((34, 34, 34))
        
        if screen_state == "start":
            draw_start_screen(screen)
        elif screen_state == "battle":
            # AI action
            ai_timer += 1
            if ai_timer >= ai_action_interval and game.enemy and game.enemy.alive:
                ai_timer = 0
                state = game.get_state()
                action = agent.select_action(state, training=False)
                game.enemy.move_by_action(action, game.walls, game.bullets)
                
            # Update bullets
            game.update_bullets()
            if game.player:
                game.player.update()
            if game.enemy:
                game.enemy.update()
                
            # Check game over
            if (game.player and not game.player.alive) or (game.enemy and not game.enemy.alive):
                game.game_over = True
                game.winner = "enemy" if (game.player and not game.player.alive) else "player"
            if game.game_over:
                screen_state = "end"
                
            game.draw()
            draw_battle_ui(screen, game)
            
        elif screen_state == "end":
            game.draw()
            draw_end_screen(screen, game)
            
        pygame.display.flip()
        clock.tick(60)
        player_shoot_cooldown = max(0, player_shoot_cooldown - 1)
        
    pygame.quit()


def load_zh_font(size: int) -> pygame.font.Font:
    """Load Chinese-supporting font (prefer Windows fonts, fallback to default)"""
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",   # Microsoft YaHei
        "C:/Windows/Fonts/msyh.ttf",
        "C:/Windows/Fonts/simhei.ttf", # SimHei
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return pygame.font.Font(path, size)
            except Exception:
                continue
    # Fallback: try system Chinese font names, then default font
    try:
        return pygame.font.SysFont("Microsoft YaHei", size)
    except Exception:
        try:
            return pygame.font.SysFont("SimHei", size)
        except Exception:
            return pygame.font.Font(None, size)

def draw_start_screen(screen):
    """Start screen: game name, rules, key instructions"""
    font_large = load_zh_font(72)
    font_small = load_zh_font(28)
    
    title = font_large.render("CDS524 Tank Battle", True, (255, 200, 100))
    screen.blit(title, (200, 150))
    
    rules = [
        "Game Rules:",
        "- Player (Blue) vs AI Enemy (Red)",
        "- Destroy opponent tank to win",
        "- Health: 3, -1 when hit",
        "",
        "Key Instructions:",
        "Y - Start Game",
        "W A S D - Move",
        "SPACE - Shoot",
        "R - Restart",
        "ESC - Quit",
    ]
    y = 280
    for line in rules:
        text = font_small.render(line, True, (200, 200, 200))
        screen.blit(text, (150, y))
        y += 28
        
    hint = font_small.render("Press Y to Start", True, (100, 255, 100))
    screen.blit(hint, (300, 550))


def draw_battle_ui(screen, game):
    """Battle UI: health, reward, action display"""
    font = load_zh_font(24)
    
    if game.player and game.player.alive:
        p_text = font.render(f"Player HP: {game.player.lives}", True, (100, 200, 255))
        screen.blit(p_text, (10, 10))
    if game.enemy and game.enemy.alive:
        e_text = font.render(f"Enemy HP: {game.enemy.lives}", True, (200, 200, 200))
        screen.blit(e_text, (10, 35))
        
    action_text = font.render(f"AI Action: {ACTION_NAMES[game.last_enemy_action]}", True, (255,255, 100))
    screen.blit(action_text, (10, 60))
    
    reward_text = font.render(f"Reward: {game.current_reward:.2f}", True, (150, 255, 150))
    screen.blit(reward_text, (10, 85))


def draw_end_screen(screen, game):
    """End screen: Game Over, restart/quit prompt"""
    overlay = pygame.Surface((800, 800))
    overlay.set_alpha(180)
    overlay.fill((0, 0, 0))
    screen.blit(overlay, (0, 0))
    
    font_large = load_zh_font(80)
    font_small = load_zh_font(36)
    
    if game.winner == "player":
        text = font_large.render("You Win!", True, (100, 255, 100))
    elif game.winner == "enemy":
        text = font_large.render("AI Wins!", True, (255, 100, 100))
    else:
        text = font_large.render("Game Over", True, (255, 200, 100))
        
    screen.blit(text, (250, 300))
    
    hint = font_small.render("Press R to Restart | ESC to Quit", True, (200, 200, 200))
    screen.blit(hint, (250, 400))


if __name__ == "__main__":
    main()
