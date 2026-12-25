import time
from collections import Counter
from datetime import datetime
import cv2, joblib
import numpy as np
from common import faces_and_embeddings
from db import connect, export_sheet

THRESHOLD = 0.9   # larger distance = Unknown; tune it on your data
AWAY = 3          # seconds out of view before it counts as coming back
data = joblib.load("model.joblib")
con = connect()
students = dict(con.execute("SELECT id, name FROM students"))
today = f"{datetime.now():%Y-%m-%d}"
with con:
    con.execute("INSERT OR IGNORE INTO lectures VALUES (?)", (today,))
export_sheet(con)

def show_card(sid, name, status):
    """Window with the chosen photo (photos/<id>.jpg) and the student data."""
    card = np.full((520, 400, 3), 255, np.uint8)
    photo = None
    for ext in ("jpg", "jpeg", "png"):
        photo = cv2.imread(f"photos/{sid}.{ext}")
        if photo is not None:
            break
    if photo is None:
        cv2.putText(card, "No photo", (130, 200), 0, 1, (128, 128, 128), 2)
    else:
        scale = min(400 / photo.shape[1], 400 / photo.shape[0])
        photo = cv2.resize(photo, None, fx=scale, fy=scale)
        h, w = photo.shape[:2]
        x, y = (400 - w) // 2, (400 - h) // 2
        card[y:y + h, x:x + w] = photo
    for i, line in enumerate((f"ID: {sid}", f"Name: {name}", status)):
        cv2.putText(card, line, (20, 435 + i * 35), 0, 0.8, (0, 0, 0), 2)
    cv2.imshow("student info", card)

seen, last_seen, message = Counter(), {}, {}
cam = cv2.VideoCapture(0)
while True:
    ok, frame = cam.read()
    if not ok:
        break
    boxes, embs = faces_and_embeddings(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    for box, e in zip(boxes, embs):
        sid = str(data["model"].predict([e])[0])
        text, color = "Unknown", (0, 0, 255)
        if sid in students and np.linalg.norm(e - data["centroids"][sid]) <= THRESHOLD:
            now = time.time()
            if now - last_seen.get(sid, 0) > AWAY:
                seen[sid] = 0
                message.pop(sid, None)
            last_seen[sid] = now
            seen[sid] += 1
            if seen[sid] >= 5 and sid not in message:
                with con:
                    cur = con.execute("INSERT OR IGNORE INTO attendance VALUES (?, ?, ?)",
                                      (sid, today, f"{datetime.now():%H:%M:%S}"))
                message[sid] = "registered" if cur.rowcount else "already registered"
                total = con.execute("SELECT COUNT(*) FROM attendance WHERE id = ?", (sid,)).fetchone()[0]
                print(f"ID: {sid} | Name: {students[sid]} | {message[sid]} | lectures attended: {total}")
                export_sheet(con)
                show_card(sid, students[sid], message[sid])
            text, color = f"{sid} {students[sid]}: {message.get(sid, 'checking...')}", (0, 255, 0)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, y1 - 8), 0, 0.6, color, 2)
    cv2.imshow("attendance - press q to finish", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cam.release()
cv2.destroyAllWindows()
export_sheet(con)
