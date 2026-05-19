import pygame
import math
import csv
import time
import os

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
    "Bored",
    "Enjoying"
]

# ---------- PERSISTENT MATCH COUNTER ----------
def get_last_match_id():
    if not os.path.isfile("dataset.csv"):
        return 0
    try:
        with open("dataset.csv", "r") as f:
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
        boss_max_health = 180
        boss_damage = 3
        hit_cooldown = 0.6
    elif level == "Normal":
        boss_speed = 3.5
        boss_max_health = 230
        boss_damage = 4.5
        hit_cooldown = 0.55
    elif level == "Medium":
        boss_speed = 4.2
        boss_max_health = 280
        boss_damage = 6
        hit_cooldown = 0.5
    elif level == "Hard":
        boss_speed = 5
        boss_max_health = 340
        boss_damage = 8
        hit_cooldown = 0.45
    else:
        boss_speed = 6
        boss_max_health = 420
        boss_damage = 11
        hit_cooldown = 0.35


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
        difficulty_name,
        "", "", "",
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
        "",
        consent
    ]

    dataset_rows.append(row)


def write_csv(rows):
    file_exists = os.path.isfile("dataset.csv")
    with open("dataset.csv","a",newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "match_id","difficulty","phase","result","engagement_score",
                "shots_fired","shots_hit","accuracy","click_freq",
                "avg_mouse_speed","mouse_var","aim_error",
                "movement_presses","direction_changes","distance_moved",
                "idle_ratio","proximity_time",
                "damage_taken","damage_dealt",
                "player_health","low_health_time",
                "survival_time","aggression_index",
                "emotion","consent"
            ])
        writer.writerows(rows)


def draw_center(text,y):
    t = font.render(text,True,(255,255,255))
    screen.blit(t,(WIDTH//2-t.get_width()//2,y))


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
                    state="difficulty"
                elif event.key==pygame.K_n:
                    consent="No"
                    state="difficulty"

    # ---------- DIFFICULTY SCREEN ----------
    elif state=="difficulty":

        draw_center("Select Difficulty",130)
        draw_center("1 - Easy",190)
        draw_center("2 - Normal",230)
        draw_center("3 - Medium",270)
        draw_center("4 - Hard",310)
        draw_center("5 - Extreme",350)

        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                running=False

            if event.type==pygame.KEYDOWN:
                if event.key in [pygame.K_1,pygame.K_2,pygame.K_3,pygame.K_4,pygame.K_5]:

                    if event.key==pygame.K_1: set_difficulty("Easy")
                    elif event.key==pygame.K_2: set_difficulty("Normal")
                    elif event.key==pygame.K_3: set_difficulty("Medium")
                    elif event.key==pygame.K_4: set_difficulty("Hard")
                    else: set_difficulty("Extreme")

                    match_id_counter+=1
                    current_match_id=match_id_counter

                    player_pos=[100,300]
                    boss_pos=[700,300]
                    bullets=[]
                    player_health=100
                    boss_health=boss_max_health
                    last_hit_time=0

                    match_start=time.time()
                    window_start=time.time()
                    dataset_rows=[]
                    ws=reset_window()

                    state="game"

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
        pygame.draw.rect(screen,(0,255,0),(20,20,player_health*2,20))

        pygame.draw.rect(screen,(255,0,0),(WIDTH-220,20,200,20))
        boss_bar=(boss_health/boss_max_health)*200
        pygame.draw.rect(screen,(0,255,0),(WIDTH-220,20,boss_bar,20))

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
                survey_phase="Start"
                phase_emotions={"Start":None,"Middle":None,"End":None}
                state="survey"

    # ---------- SURVEY ----------
    elif state=="survey":

        draw_center(f"{survey_phase} Phase State",150)
        for i,e in enumerate(EMOTIONS):
            draw_center(f"{i+1} - {e}",220+i*40)

        for event in pygame.event.get():
            if event.type==pygame.KEYDOWN and pygame.K_1<=event.key<=pygame.K_4:
                phase_emotions[survey_phase]=EMOTIONS[event.key-pygame.K_1]

                if survey_phase=="Start":
                    survey_phase="Middle"
                elif survey_phase=="Middle":
                    survey_phase="End"
                else:
                    state="engagement"

    # ---------- ENGAGEMENT ----------
    elif state=="engagement":

        draw_center("Rate Overall Engagement (0-9)",200)

        for event in pygame.event.get():
            if event.type==pygame.KEYDOWN:
                if pygame.K_1<=event.key<=pygame.K_9:
                    engagement_score=event.key-pygame.K_0
                elif event.key==pygame.K_0:
                    engagement_score=10
                else:
                    continue

                total_time=dataset_rows[-1][21]

                for row in dataset_rows:
                    progress=row[21]/total_time
                    if progress<=0.33:
                        row[2]="Start"
                        row[-2]=phase_emotions["Start"]
                    elif progress<=0.66:
                        row[2]="Middle"
                        row[-2]=phase_emotions["Middle"]
                    else:
                        row[2]="End"
                        row[-2]=phase_emotions["End"]

                    row[3]=result_text
                    row[4]=engagement_score

                write_csv(dataset_rows)
                state="restart"

    # ---------- RESTART ----------
    elif state=="restart":

        draw_center("Press R to Restart or Q to Quit",250)

        for event in pygame.event.get():
            if event.type==pygame.KEYDOWN:
                if event.key==pygame.K_r:
                    state="difficulty"
                if event.key==pygame.K_q:
                    running=False

    pygame.display.flip()

pygame.quit()
