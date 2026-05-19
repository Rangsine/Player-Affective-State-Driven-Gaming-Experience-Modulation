import pygame
import math
import csv
import time
import os
import joblib
import numpy as np
import sys

pygame.init()

WIDTH, HEIGHT = 900, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Emotion Adaptive Boss")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 36)

WINDOW_DURATION = 2

EMOTIONS = [
    "Frustrated",
    "Flow",
    "Anxious",
    "Bored",
    "Enjoying"
]

# Load trained affect model
try:
    affect_model = joblib.load('affect_model.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please run train_model.py first to generate the model files.")
    sys.exit(1)

# Prediction buffer: stores last 3 window feature vectors for smoothed prediction
prediction_buffer = []
current_predicted_emotion = "Unknown"
last_difficulty_change_time = 0
DIFFICULTY_CHANGE_COOLDOWN = 10  # seconds

# Episode tracking: each episode = continuous stretch at one difficulty level
episodes = []           # list of dicts: {episode_id, difficulty, start_time, end_time}
current_episode_id = 1
current_episode_start = 0

DIFFICULTY_ORDER = ['Easy', 'Normal', 'Medium', 'Hard', 'Extreme']

# ---------- PERSISTENT MATCH COUNTER ----------
def get_last_match_id():
    if not os.path.isfile("dataset_v3.csv"):
        return 0
    try:
        with open("dataset_v3.csv", "r") as f:
            rows = list(csv.reader(f))
            if len(rows) <= 1:
                return 0
            return int(rows[-1][0])
    except:
        return 0

match_id_counter = get_last_match_id()

consent = None

state = "consent"

# ---------- DIFFICULTY ----------
def set_difficulty(level):
    global boss_speed, boss_max_health, boss_damage, hit_cooldown, difficulty_name
    difficulty_name = level

    if level == "Easy":
        boss_speed = 2.8
        boss_max_health = 400
        boss_damage = 2
        hit_cooldown = 0.8
    elif level == "Normal":
        boss_speed = 3.5
        boss_max_health = 500
        boss_damage = 3
        hit_cooldown = 0.75
    elif level == "Medium":
        boss_speed = 4.2
        boss_max_health = 600
        boss_damage = 4
        hit_cooldown = 0.7
    elif level == "Hard":
        boss_speed = 5
        boss_max_health = 700
        boss_damage = 5
        hit_cooldown = 0.65
    else:  # Extreme
        boss_speed = 6
        boss_max_health = 800
        boss_damage = 7
        hit_cooldown = 0.6


# ---------- TELEMETRY ----------
def reset_window():
    return {
        "shots_fired":0,"shots_hit":0,
        "mouse_speeds":[],"aim_errors":[],
        "movement_presses":0,"direction_changes":0,
        "distance_moved":0,"idle_time":0,
        "proximity_time":0,"damage_taken":0,
        "damage_dealt":0,"low_health_time":0,
        "prev_keys":None
    }

def compute_window():
    global current_predicted_emotion
    global last_difficulty_change_time, current_episode_id, current_episode_start
    global boss_speed, boss_max_health, boss_damage, hit_cooldown

    duration = WINDOW_DURATION
    shots = ws["shots_fired"]
    hits = ws["shots_hit"]

    accuracy = hits/shots if shots>0 else 0
    click_freq = shots/duration
    avg_mouse = sum(ws["mouse_speeds"])/len(ws["mouse_speeds"]) if ws["mouse_speeds"] else 0
    mouse_var = sum((x-avg_mouse)**2 for x in ws["mouse_speeds"])/len(ws["mouse_speeds"]) if ws["mouse_speeds"] else 0
    aim_error = sum(ws["aim_errors"])/len(ws["aim_errors"]) if ws["aim_errors"] else 0
    aggression = click_freq * ws["proximity_time"]

    row = [
        current_match_id,
        current_episode_id,
        difficulty_name,
        "", "",                         # result, engagement_score (filled later)
        shots, hits, accuracy, click_freq,
        avg_mouse, mouse_var, aim_error,
        ws["movement_presses"], ws["direction_changes"],
        ws["distance_moved"],
        ws["idle_time"]/duration,
        ws["proximity_time"],
        ws["damage_taken"], ws["damage_dealt"],
        player_health,
        ws["low_health_time"],
        time.time()-match_start,
        aggression,
        "",                             # predicted_emotion (filled after prediction below)
        "",                             # reported_emotion (filled at survey)
        consent
    ]

    dataset_rows.append(row)

    # Build feature vector in the exact order the model expects
    import pandas as pd

    feature_dict = {
        'shots_fired': shots,
        'shots_hit': hits,
        'accuracy': accuracy,
        'click_freq': click_freq,
        'avg_mouse_speed': avg_mouse,
        'mouse_var': mouse_var,
        'aim_error': aim_error,
        'movement_presses': ws["movement_presses"],
        'direction_changes': ws["direction_changes"],
        'distance_moved': ws["distance_moved"],
        'idle_ratio': ws["idle_time"] / duration,
        'proximity_time': ws["proximity_time"],
        'damage_taken': ws["damage_taken"],
        'damage_dealt': ws["damage_dealt"],
        'player_health': player_health,
        'low_health_time': ws["low_health_time"],
        'survival_time': time.time() - match_start,
        'aggression_index': aggression,
        'difficulty_Easy': 1 if difficulty_name == 'Easy' else 0,
        'difficulty_Normal': 1 if difficulty_name == 'Normal' else 0,
        'difficulty_Medium': 1 if difficulty_name == 'Medium' else 0,
        'difficulty_Hard': 1 if difficulty_name == 'Hard' else 0,
        'difficulty_Extreme': 1 if difficulty_name == 'Extreme' else 0,
    }

    feature_vector = [feature_dict[col] for col in feature_columns]

    # Add to prediction buffer (keep last 3 only)
    prediction_buffer.append(feature_vector)
    if len(prediction_buffer) > 3:
        prediction_buffer.pop(0)

    # Get smoothed emotion prediction and fill into last row
    current_predicted_emotion = get_smoothed_emotion(prediction_buffer)
    dataset_rows[-1][-3] = current_predicted_emotion  # fills predicted_emotion column

    # Adjust difficulty if cooldown has passed
    if time.time() - last_difficulty_change_time >= DIFFICULTY_CHANGE_COOLDOWN:
        new_difficulty = adjust_difficulty(current_predicted_emotion, difficulty_name)
        if new_difficulty != difficulty_name:
            # Close current episode and start a new one
            episodes.append({
                'episode_id': current_episode_id,
                'difficulty': difficulty_name,
                'start_time': current_episode_start,
                'end_time': time.time() - match_start
            })
            current_episode_id += 1
            current_episode_start = time.time() - match_start
            set_difficulty(new_difficulty)
            last_difficulty_change_time = time.time()


def write_csv(rows):
    file_exists = os.path.isfile("dataset_v3.csv")
    with open("dataset_v3.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "match_id", "episode_id", "difficulty", "result", "engagement_score",
                "shots_fired", "shots_hit", "accuracy", "click_freq",
                "avg_mouse_speed", "mouse_var", "aim_error",
                "movement_presses", "direction_changes", "distance_moved",
                "idle_ratio", "proximity_time",
                "damage_taken", "damage_dealt",
                "player_health", "low_health_time",
                "survival_time", "aggression_index",
                "predicted_emotion", "reported_emotion", "consent"
            ])
        writer.writerows(rows)


def draw_center(text,y):
    t = font.render(text,True,(255,255,255))
    screen.blit(t,(WIDTH//2-t.get_width()//2,y))


def get_smoothed_emotion(buffer):
    """Averages predicted probabilities over last 3 windows and returns smoothed emotion."""
    import pandas as pd
    if not buffer:
        return "Unknown"
    all_probas = []
    for fv in buffer:
        df = pd.DataFrame([fv], columns=feature_columns)
        all_probas.append(affect_model.predict_proba(df)[0])
    avg_proba = np.mean(all_probas, axis=0)
    return label_encoder.inverse_transform([avg_proba.argmax()])[0]


def adjust_difficulty(emotion, current_difficulty):
    """
    Difficulty mapping:
    Bored      -> increase difficulty one step
    Frustrated -> decrease difficulty one step
    Anxious    -> decrease difficulty one step
    Flow       -> no change
    Enjoying   -> no change
    """
    idx = DIFFICULTY_ORDER.index(current_difficulty)
    if emotion == 'Bored':
        new_idx = min(idx + 1, len(DIFFICULTY_ORDER) - 1)
    elif emotion in ['Frustrated', 'Anxious']:
        new_idx = max(idx - 1, 0)
    else:
        new_idx = idx
    return DIFFICULTY_ORDER[new_idx]


# ---------- MAIN LOOP ----------
running = True

while running:
    dt = clock.tick(60)/1000
    screen.fill((20,20,20))
    mouse_x, mouse_y = pygame.mouse.get_pos()

    # ---------- CONSENT SCREEN ----------
    if state=="consent":

        draw_center("Data Collection Consent",120)
        draw_center("We would like to collect gameplay telemetry",170)
        draw_center("data for research purposes.",210)
        draw_center("Do you consent to participate?",270)
        draw_center("Y - Yes",330)
        draw_center("N - No",370)

        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                running=False

            if event.type==pygame.KEYDOWN:
                if event.key==pygame.K_y:
                    consent="Yes"
                    state="start_match"
                elif event.key==pygame.K_n:
                    consent="No"
                    state="start_match"

    # ---------- START MATCH (invisible: inits state then jumps to game) ----------
    elif state=="start_match":
        # Adaptive game starts at Hard — the model will adjust from here.
        set_difficulty("Hard")

        match_id_counter += 1
        current_match_id = match_id_counter

        player_pos = [100, 300]
        boss_pos = [700, 300]
        bullets = []
        player_health = 200          # increased from 100 for longer matches
        boss_health = boss_max_health
        last_hit_time = 0

        match_start = time.time()
        window_start = time.time()
        dataset_rows = []
        ws = reset_window()

        # Reset adaptive system state
        prediction_buffer.clear()
        current_predicted_emotion = "Unknown"
        last_difficulty_change_time = 0
        episodes = []
        current_episode_id = 1
        current_episode_start = 0

        state = "game"

    # ---------- GAME ----------
    elif state=="game":

        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                running=False
            if event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
                dx=mouse_x-player_pos[0]
                dy=mouse_y-player_pos[1]
                dist=math.hypot(dx,dy)
                if dist!=0:
                    dx/=dist; dy/=dist
                bullets.append([player_pos[0],player_pos[1],dx,dy])
                ws["shots_fired"]+=1

        keys=pygame.key.get_pressed()
        moved=False
        current_dir=(keys[pygame.K_w],keys[pygame.K_s],keys[pygame.K_a],keys[pygame.K_d])

        if keys[pygame.K_w]: player_pos[1]-=5; moved=True
        if keys[pygame.K_s]: player_pos[1]+=5; moved=True
        if keys[pygame.K_a]: player_pos[0]-=5; moved=True
        if keys[pygame.K_d]: player_pos[0]+=5; moved=True

        if moved: ws["movement_presses"]+=1
        else: ws["idle_time"]+=dt

        if ws["prev_keys"] and ws["prev_keys"]!=current_dir:
            ws["direction_changes"]+=1
        ws["prev_keys"]=current_dir

        ws["distance_moved"]+=5*dt*60

        dx=player_pos[0]-boss_pos[0]
        dy=player_pos[1]-boss_pos[1]
        dist=math.hypot(dx,dy)

        if dist!=0:
            boss_pos[0]+=boss_speed*dx/dist
            boss_pos[1]+=boss_speed*dy/dist

        if dist<50:
            if time.time()-last_hit_time>hit_cooldown:
                player_health-=boss_damage
                player_health=max(player_health,0)
                ws["damage_taken"]+=boss_damage
                last_hit_time=time.time()

        if dist<150:
            ws["proximity_time"]+=dt

        for b in bullets[:]:
            b[0]+=b[2]*12
            b[1]+=b[3]*12
            if math.hypot(b[0]-boss_pos[0],b[1]-boss_pos[1])<50:
                boss_health-=5
                boss_health=max(boss_health,0)
                ws["shots_hit"]+=1
                ws["damage_dealt"]+=5
                bullets.remove(b)
            elif b[0]<0 or b[0]>WIDTH or b[1]<0 or b[1]>HEIGHT:
                bullets.remove(b)

        ws["mouse_speeds"].append(math.hypot(mouse_x-player_pos[0],mouse_y-player_pos[1]))
        ws["aim_errors"].append(math.hypot(mouse_x-boss_pos[0],mouse_y-boss_pos[1]))

        if player_health<30:
            ws["low_health_time"]+=dt

        if time.time()-window_start>=WINDOW_DURATION:
            compute_window()
            ws=reset_window()
            window_start=time.time()

        pygame.draw.circle(screen,(0,200,255),player_pos,20)
        pygame.draw.line(screen,(0,255,255),player_pos,(mouse_x,mouse_y),2)
        pygame.draw.circle(screen,(255,50,50),boss_pos,50)

        for b in bullets:
            pygame.draw.circle(screen,(255,255,0),(int(b[0]),int(b[1])),5)

        pygame.draw.rect(screen,(255,0,0),(20,20,200,20))
        pygame.draw.rect(screen,(0,255,0),(20,20,player_health,20))

        pygame.draw.rect(screen,(255,0,0),(WIDTH-220,20,200,20))
        boss_bar=(boss_health/boss_max_health)*200
        pygame.draw.rect(screen,(0,255,0),(WIDTH-220,20,boss_bar,20))

        # HUD: predicted emotion and current difficulty
        emotion_text = font.render(f"Predicted: {current_predicted_emotion}", True, (255, 220, 0))
        difficulty_text = font.render(f"Difficulty: {difficulty_name}", True, (255, 220, 0))
        screen.blit(emotion_text, (20, 55))
        screen.blit(difficulty_text, (20, 90))

        if boss_health<=0 or player_health<=0:
            compute_window()
            result_text="Win" if boss_health<=0 else "Lose"
            state="result"

    # ---------- RESULT ----------
    elif state=="result":
        draw_center(f"YOU {result_text.upper()}!",220)
        draw_center("Press any key to continue",280)

        for event in pygame.event.get():
            if event.type==pygame.KEYDOWN:
                state = "engagement"

    # ---------- ENGAGEMENT ----------
    elif state == "engagement":
        draw_center("Rate Overall Engagement (0-9)", 200)

        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if pygame.K_1 <= event.key <= pygame.K_9:
                    engagement_score = event.key - pygame.K_0
                elif event.key == pygame.K_0:
                    engagement_score = 10
                else:
                    continue

                for row in dataset_rows:
                    row[3] = result_text
                    row[4] = engagement_score

                write_csv(dataset_rows)
                state = "restart"

    # ---------- RESTART ----------
    elif state=="restart":

        draw_center("Press R to Restart or Q to Quit",250)

        for event in pygame.event.get():
            if event.type==pygame.KEYDOWN:
                if event.key==pygame.K_r:
                    state="start_match"
                if event.key==pygame.K_q:
                    running=False

    pygame.display.flip()

pygame.quit()
