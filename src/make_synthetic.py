"""
Generate a small, CERT-r4.2-shaped synthetic dataset.

This exists so the pipeline can be developed and tested before the real
5+ GB CERT download is in place, and so unit-level checks run in seconds.

The schema matches r4.2 exactly (same columns, same MM/DD/YYYY timestamp
format, same LDAP layout, same answers/insiders.csv). Volumes are tiny by
comparison and the "malicious" behaviour is crude. NOTHING produced here
should ever be reported as a result -- it is a plumbing test only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .io_utils import LOG

RNG = np.random.default_rng(config.RANDOM_SEED)

N_USERS = 60
N_MALICIOUS = 3
N_DAYS = 120
START = pd.Timestamp("2010-01-04")

ROLES = ["ITAdmin", "Salesman", "Engineer", "Director", "Technician"]
DOMAINS = ["wikipedia.org", "news.com", "dropbox.com", "wikileaks.org",
           "mail.com", "intranet.dtaa.com", "jobhuntersbible.com"]
EXTS = ["doc", "pdf", "zip", "exe", "jpg", "txt"]


def _fmt(ts: pd.Timestamp) -> str:
    return ts.strftime(config.DATE_FORMAT)


def _stamp(day: pd.Timestamp, hour: int) -> pd.Timestamp:
    return day + pd.Timedelta(hours=int(hour),
                              minutes=int(RNG.integers(0, 60)),
                              seconds=int(RNG.integers(0, 60)))


def generate() -> None:
    users = [f"USR{i:04d}" for i in range(N_USERS)]
    malicious = users[:N_MALICIOUS]
    days = [START + pd.Timedelta(days=d) for d in range(N_DAYS)]

    # Malicious window: last 25 days of the simulation
    mal_start, mal_end = days[-25], days[-1]

    logon, device, filerows, email, http = [], [], [], [], []
    eid = 0

    for user in users:
        pc = f"PC-{RNG.integers(1000, 9999)}"
        for day in days:
            weekend = day.weekday() in config.WEEKEND_DAYS
            bad = user in malicious and mal_start <= day <= mal_end

            if weekend and not bad and RNG.random() > 0.08:
                continue

            # ---- logon / logoff
            on_hour = int(RNG.integers(21, 24)) if bad and RNG.random() < 0.6 else int(RNG.integers(7, 10))
            off_hour = min(23, on_hour + int(RNG.integers(2, 9)))
            t_on = _stamp(day, on_hour)
            t_off = _stamp(day, off_hour)
            eid += 1
            logon.append((f"{{E{eid}}}", _fmt(t_on), user, pc, "Logon"))
            eid += 1
            logon.append((f"{{E{eid}}}", _fmt(t_off), user, pc, "Logoff"))

            # ---- device
            n_dev = int(RNG.poisson(2.5 if bad else 0.25))
            dev_windows = []
            for _ in range(n_dev):
                c = _stamp(day, int(RNG.integers(on_hour, max(on_hour + 1, off_hour))))
                d = c + pd.Timedelta(minutes=int(RNG.integers(5, 90)))
                dev_windows.append((c, d))
                eid += 1
                device.append((f"{{E{eid}}}", _fmt(c), user, pc, "Connect"))
                eid += 1
                device.append((f"{{E{eid}}}", _fmt(d), user, pc, "Disconnect"))

            # ---- file
            n_file = int(RNG.poisson(35 if bad else 6))
            for _ in range(n_file):
                if dev_windows and RNG.random() < (0.7 if bad else 0.1):
                    c, d = dev_windows[int(RNG.integers(len(dev_windows)))]
                    ts = c + (d - c) * RNG.random()
                else:
                    ts = _stamp(day, int(RNG.integers(on_hour, max(on_hour + 1, off_hour))))
                ext = EXTS[int(RNG.integers(len(EXTS)))]
                eid += 1
                filerows.append((f"{{E{eid}}}", _fmt(pd.Timestamp(ts)), user, pc,
                                 f"{RNG.integers(1e5, 9e5)}.{ext}", "-"))

            # ---- email
            n_mail = int(RNG.poisson(9 if bad else 5))
            for _ in range(n_mail):
                ts = _stamp(day, int(RNG.integers(on_hour, max(on_hour + 1, off_hour))))
                n_to = int(RNG.integers(1, 4))
                ext_prob = 0.75 if bad else 0.15
                to = ";".join(
                    f"p{RNG.integers(100, 999)}@" +
                    ("gmail.com" if RNG.random() < ext_prob else config.ORG_DOMAIN)
                    for _ in range(n_to)
                )
                eid += 1
                email.append((
                    f"{{E{eid}}}", _fmt(ts), user, pc, to, "", "",
                    f"{user.lower()}@{config.ORG_DOMAIN}",
                    int(RNG.integers(2000, 60000 if not bad else 900000)),
                    int(RNG.integers(0, 4 if not bad else 9)), "-",
                ))

            # ---- http
            n_web = int(RNG.poisson(45 if bad else 25))
            for _ in range(n_web):
                ts = _stamp(day, int(RNG.integers(on_hour, max(on_hour + 1, off_hour))))
                dom = DOMAINS[int(RNG.integers(len(DOMAINS)))]
                eid += 1
                http.append((f"{{E{eid}}}", _fmt(ts), user, pc,
                             f"http://{dom}/page{RNG.integers(1, 500)}"))

    config.DATA_RAW.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(logon, columns=["id", "date", "user", "pc", "activity"]).to_csv(
        config.DATA_RAW / "logon.csv", index=False)
    pd.DataFrame(device, columns=["id", "date", "user", "pc", "activity"]).to_csv(
        config.DATA_RAW / "device.csv", index=False)
    pd.DataFrame(filerows, columns=["id", "date", "user", "pc", "filename", "content"]).to_csv(
        config.DATA_RAW / "file.csv", index=False)
    pd.DataFrame(email, columns=["id", "date", "user", "pc", "to", "cc", "bcc",
                                 "from", "size", "attachments", "content"]).to_csv(
        config.DATA_RAW / "email.csv", index=False)
    pd.DataFrame(http, columns=["id", "date", "user", "pc", "url"]).to_csv(
        config.DATA_RAW / "http.csv", index=False)

    # ---- LDAP snapshot
    ldap_dir = config.DATA_RAW / config.LDAP_DIR
    ldap_dir.mkdir(exist_ok=True)
    pd.DataFrame({
        "employee_name": [f"Person {i}" for i in range(N_USERS)],
        "user_id": users,
        "email": [f"{u.lower()}@{config.ORG_DOMAIN}" for u in users],
        "role": [ROLES[i % len(ROLES)] for i in range(N_USERS)],
        "business_unit": ["BU-1"] * N_USERS,
        "functional_unit": [f"FU-{i % 4}" for i in range(N_USERS)],
        "department": [f"Dept-{i % 6}" for i in range(N_USERS)],
        "team": [f"Team-{i % 8}" for i in range(N_USERS)],
        "supervisor": ["Person 0"] * N_USERS,
    }).to_csv(ldap_dir / "2010-01.csv", index=False)

    # ---- answers
    ans_dir = config.DATA_RAW / "answers"
    ans_dir.mkdir(exist_ok=True)
    pd.DataFrame({
        "dataset": ["r4.2-synthetic"] * N_MALICIOUS,
        "scenario": [1, 2, 3][:N_MALICIOUS],
        "details": ["synthetic"] * N_MALICIOUS,
        "user": malicious,
        "start": [_fmt(mal_start)] * N_MALICIOUS,
        "end": [_fmt(mal_end)] * N_MALICIOUS,
    }).to_csv(ans_dir / "insiders.csv", index=False)

    LOG.info(
        "Synthetic dataset written to %s  (%d users, %d days, %d malicious)",
        config.DATA_RAW, N_USERS, N_DAYS, N_MALICIOUS,
    )


if __name__ == "__main__":
    generate()
