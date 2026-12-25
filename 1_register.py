import time
from pathlib import Path
import cv2
from db import connect

sid = input("Student ID (numbers): ").strip()
name = input("Student name (English): ").strip()
con = connect()
with con:
    con.execute("INSERT OR REPLACE INTO students VALUES (?, ?)", (sid, name))

folder = Path("dataset") / sid
old = Path("dataset") / name
if old.is_dir() and not folder.exists():     # reuse photos taken earlier
    old.rename(folder)
    print("Old photos linked to ID", sid)
else:
    folder.mkdir(parents=True, exist_ok=True)
    cam = cv2.VideoCapture(0)
    count, last = 0, 0
    while count < 30:
        ok, frame = cam.read()
        if not ok:
            break
        if time.time() - last > 0.5:
            cv2.imwrite(str(folder / f"{count:02d}.jpg"), frame)
            count, last = count + 1, time.time()
        view = frame.copy()
        cv2.putText(view, f"{count}/30  move your head", (10, 30), 0, 0.8, (0, 255, 0), 2)
        cv2.imshow("register", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()
print("Registered:", sid, name)
