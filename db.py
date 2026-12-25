import sqlite3
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

def connect():
    con = sqlite3.connect("students.db")
    con.execute("CREATE TABLE IF NOT EXISTS students (id TEXT PRIMARY KEY, name TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS lectures (date TEXT PRIMARY KEY)")
    con.execute("CREATE TABLE IF NOT EXISTS attendance (id TEXT, date TEXT, time TEXT, PRIMARY KEY (id, date))")
    return con

def export_sheet(con, path="attendance.xlsx"):
    dates = [r[0] for r in con.execute("SELECT date FROM lectures ORDER BY date")]
    done = set(con.execute("SELECT id, date FROM attendance"))
    wb = Workbook()
    ws = wb.active
    ws.append(["ID", "Name", *dates, "Attended", "Absent"])
    for sid, name in con.execute("SELECT id, name FROM students ORDER BY id"):
        marks = ["✓" if (sid, d) in done else "✗" for d in dates]
        n = marks.count("✓")
        ws.append([sid, name, *marks, n, len(dates) - n])
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal="center")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        ws.column_dimensions[cell.column_letter].width = 14
    ws.column_dimensions["B"].width = 25
    try:
        wb.save(path)
    except PermissionError:
        print("Close attendance.xlsx in Excel, it could not be updated")
