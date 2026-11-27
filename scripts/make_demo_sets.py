#!/usr/bin/env python3
"""Build the named demo text sets in ``demo/sets/`` (fixed seed).

Demo mode lets a visitor pick one of these sets instead of the bundled course
feedback sample (``demo/sample_comments.txt``, built by
``make_demo_comments.py``). Each set is a ``.txt`` file with one text per
line, the format the app ingests; ``demo/sets/index.json`` lists every set
(the course feedback sample first) with its title, size and languages.

The texts are composed from the sentence pools below with a seeded RNG, so a
rebuild is byte for byte identical (``--check`` fails when they are stale). Every
personal detail is fictional by construction: people come from the invented
name pools of ``make_demo_comments.py``, e-mail domains are the reserved
``example.*`` names (RFC 2606) or ``.invalid`` (RFC 6761), phone numbers come
from the ranges set aside for drama (UK 07700 900xxx and 020 7946 0xxx, US
555-01xx), IBANs carry the bank code ``DEMO``, national insurance numbers use
the never-issued ``QQ`` prefix, and institutions, streets and towns are
invented.

Usage::

    python scripts/make_demo_sets.py            # rebuild demo/sets/
    python scripts/make_demo_sets.py --check    # fail if demo/sets/ is stale
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
SETS = DEMO / "sets"
SEED = 20261123


def _comments_module():
    spec = importlib.util.spec_from_file_location(
        "make_demo_comments", Path(__file__).with_name("make_demo_comments.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


MDC = _comments_module()

INSTITUTIONS = [
    "Larkfield College", "Ostmere University", "Brackwater Institute",
    "Thornvale College of Art", "University of Quillmouth", "Fennick Cross Polytechnic",
]
TOWNS = ["Quillmouth", "Ostmere", "Brackwater", "Fennick Cross", "Saltmarsh Vale", "Hollowmere"]
DEPARTMENTS = ["Department of Data Studies", "School of Coastal Economics",
               "Faculty of Applied Linguistics", "Centre for Logistics Research",
               "Department of Organisation Science"]
COMPANIES = ["Lumen & Pike Consulting", "Corvane Logistics", "Bramblecote Analytics",
             "Halden Marsh Foods", "Ironquill Software"]
ROOMS = ["the Heron room", "the Kestrel seminar room", "room 112 in Alder House", "the Larch lecture hall",
         "meeting room 4.07 in the Quayside building"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
NICKNAMES = {
    "Bartholomew": "Bart", "Wilhelmina": "Willa", "Desmond": "Dez", "Rafferty": "Rafe",
    "Benedikt": "Benno", "Leopold": "Leo", "Ignatius": "Iggy", "Rosalind": "Ros",
    "Isolde": "Izzy", "Valeska": "Val", "Tadeusz": "Tadek", "Fabrizio": "Fab",
}
DISSERTATION_TOPICS = [
    "dynamic pricing in regional ferry networks", "trust in algorithmic hiring tools",
    "cold-chain failures in small dairy co-operatives", "remote onboarding of graduate engineers",
    "carbon labels on supermarket shelves", "volunteer retention in coastal rescue charities",
    "warehouse robot adoption and night-shift workload", "bias in automated essay scoring",
]


class Gen:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.fill = MDC.Filler(seed)
        self.fill.rng = self.rng

    def pick(self, seq):
        return self.rng.choice(seq)

    def person(self, gender: str | None = None) -> tuple[str, str]:
        return self.fill.person(gender or self.pick("ffmmx"))

    def full(self, p: tuple[str, str]) -> str:
        return f"{p[0]} {p[1]}"

    def email(self, p: tuple[str, str]) -> str:
        if self.rng.random() < 0.15:
            first = MDC._ascii(p[0]).lower()
            last = MDC._ascii(p[1]).lower().replace("-", "")
            return f"{first}.{last}@{self.pick(['mail.invalid', 'staff.invalid'])}"
        return self.fill.email(*p)

    def phone(self, intl: bool = False) -> str:
        if intl:
            return self.fill.phone("de")
        if self.rng.random() < 0.3:
            return self.fill._unique_number(lambda: f"020 7946 0{self.rng.randrange(0, 1000):03d}")
        return self.fill.phone("en")

    def sid(self) -> str:
        style = self.rng.randrange(3)
        if style == 0:
            return self.fill.sid()
        if style == 1:
            return self.fill._unique_number(lambda: f"{self.rng.randrange(20000000, 29999999)}")
        return self.fill._unique_number(lambda: f"stu{self.rng.randrange(100000, 999999)}")

    def eid(self) -> str:
        return self.fill.eid()

    def iban(self) -> str:
        return self.fill.iban(self.pick(["en", "de"]))

    def address(self, lang: str = "en") -> str:
        return f"{self.fill.address(lang)}, {self.pick(TOWNS)}"

    def ni(self) -> str:
        r = self.rng
        return f"QQ {r.randrange(10, 99)} {r.randrange(10, 99)} {r.randrange(10, 99)} {self.pick('ABCD')}"

    def date(self) -> str:
        r = self.rng
        d, m = r.randrange(1, 28), r.randrange(1, 13)
        style = r.randrange(4)
        if style == 0:
            return f"{d} {MONTHS[m - 1]} 2026"
        if style == 1:
            return f"{d:02d}/{m:02d}/2026"
        if style == 2:
            return f"2026-{m:02d}-{d:02d}"
        return f"{MONTHS[m - 1]} {d}"

    def ticket(self) -> str:
        return self.fill._unique_number(lambda: f"TKT-2026-{self.rng.randrange(10000, 99999)}")

    def initials(self, p: tuple[str, str]) -> str:
        return p[0][0] + p[1][0]


def _sentences(g: Gen, pool: list[str], k: int, **slots) -> list[str]:
    return [pool[i].format(**slots) for i in sorted(g.rng.sample(range(len(pool)), k))]


DISSERTATION_POINTS = [
    "The literature review is thorough, but the section on {topic2} wanders away from the research question.",
    "Your interview protocol was approved by the ethics committee on {date}; please attach the approval letter as an appendix.",
    "{second} (second marker) agrees that chapter 3 needs a clearer link between the hypotheses and the survey items.",
    "The regression tables are hard to read; report standard errors and drop the stars-only notation.",
    "I could not reproduce figure 4 from the shared folder, so send the cleaning script to {email} before our next meeting.",
    "The sample of 212 respondents is fine, but explain why the {inst} panel was excluded.",
    "Please book a slot with {second_first} for the methods check; Tuesdays usually work.",
    "The discussion is the strongest part of the dissertation and reads like a good journal article.",
    "Your abstract still promises a case study at {company}; either add it or remove the promise.",
    "Several references are missing page numbers, and two are cited as forthcoming although they are published.",
    "The viva is provisionally scheduled for {date} in {room}.",
    "As agreed, the deadline moves to {date}; the extension is registered under student number {sid}.",
    "Interviewee 7 is easily recognisable from the quote about the night-shift manager in {town}; anonymise it further.",
    "Good progress overall, and thank you for chasing the data request with the municipality yourself.",
    "The proposed mark is 68, pending the revisions above and the plagiarism scan.",
]
DISSERTATION_OPEN = [
    "Feedback for {student} on the draft dissertation \"{topic}\".",
    "Dear {student_first}, here are my comments on chapter 2 and 3 of your dissertation on {topic}.",
    "Second-round comments on the dissertation of {student} ({sid}), {inst}.",
    "{student_first}, quick notes after today's supervision meeting.",
]
DISSERTATION_CLOSE = [
    "Kind regards, {sup}",
    "Best, {sup_first}",
    "{sup}, dissertation supervisor, {dept}",
    "Speak soon. {sup_initials}",
    "",
]


def dissertation_feedback(g: Gen) -> tuple[str, str]:
    student, sup, second = g.person(), g.person(), g.person()
    slots = dict(
        student=g.full(student), student_first=student[0], sup=g.full(sup), sup_first=sup[0],
        sup_initials=g.initials(sup), second=g.full(second), second_first=second[0],
        topic=g.pick(DISSERTATION_TOPICS), topic2=g.pick(DISSERTATION_TOPICS), sid=g.sid(),
        inst=g.pick(INSTITUTIONS), dept=g.pick(DEPARTMENTS), company=g.pick(COMPANIES),
        date=g.date(), room=g.pick(ROOMS), town=g.pick(TOWNS), email=g.email(sup),
    )
    k = g.pick([1, 2, 3, 4, 6, 8])
    parts = [g.pick(DISSERTATION_OPEN).format(**slots), *_sentences(g, DISSERTATION_POINTS, k, **slots)]
    close = g.pick(DISSERTATION_CLOSE).format(**slots)
    return "en", " ".join(parts + ([close] if close else []))


EMAIL_SUBJECTS = ["Re: rescheduling Thursday", "Extension request", "Change of address",
                  "Fwd: reimbursement for the field trip", "Introduction", "Room booking",
                  "Question about my enrolment", "Re: Re: data access"]
EMAIL_BODY = [
    "Could we move our meeting from {date} to the following week? I am at the {town} site all day.",
    "My new address is {address}; please update the records before the next letter goes out.",
    "The reimbursement of 48.20 euros can go to {iban}, account holder {sender}.",
    "I am copying in {third}, who runs the lab and can give you access to the raw files.",
    "You can reach me on {phone} after 2 pm, or on my mobile {phone2} in the mornings.",
    "My student number is {sid}, in case you need it for the system.",
    "{third_first} mentioned that the form has to be signed by the programme director first.",
    "On {date}, {third} wrote: \"the booking for {room} is confirmed, keys at the front desk\".",
    "Please ignore my earlier message; it went to {wrong_email} by mistake.",
    "I attach the scan of my ID; my national insurance number is {ni}.",
    "Thanks again for the quick reply, it really helped.",
    "The invoice from {company} is still unpaid, reference {ticket}.",
]
EMAIL_SIGN = [
    "Best wishes, {sender} | {role}, {inst} | {phone} | {sender_email}",
    "Cheers, {sender_first}",
    "Kind regards, {sender} ({sender_email})",
    "-- {sender} | {role} | {dept} | {inst} | T {phone}",
    "Sent from my phone. {sender_initials}",
]
ROLES = ["Programme coordinator", "PhD candidate", "Lab manager", "Student adviser",
         "Finance officer", "MSc student", "Visiting researcher"]


def email(g: Gen) -> tuple[str, str]:
    sender, recip, third = g.person(), g.person(), g.person()
    slots = dict(
        sender=g.full(sender), sender_first=sender[0], sender_initials=g.initials(sender),
        sender_email=g.email(sender), recip_first=recip[0], third=g.full(third),
        third_first=third[0], date=g.date(), town=g.pick(TOWNS), address=g.address(),
        iban=g.iban(), phone=g.phone(), phone2=g.phone(), sid=g.sid(), room=g.pick(ROOMS),
        wrong_email=g.email(g.person()), ni=g.ni(), company=g.pick(COMPANIES),
        ticket=g.ticket(), role=g.pick(ROLES), inst=g.pick(INSTITUTIONS),
        dept=g.pick(DEPARTMENTS),
    )
    greet = g.pick(["Hi {recip_first},", "Dear {recip_first},", "Hello all,", "Dear colleague,"])
    body = _sentences(g, EMAIL_BODY, g.pick([1, 2, 3, 4, 5]), **slots)
    parts = [f"Subject: {g.pick(EMAIL_SUBJECTS)} |", greet.format(**slots), *body,
             g.pick(EMAIL_SIGN).format(**slots)]
    return "en", " ".join(parts)


MEETING_ITEMS = [
    "Budget: {a_first} reported that the travel budget is 80 percent spent; no new trips before {date}.",
    "Hiring: two candidates shortlisted, {cand1} and {cand2}; interviews in {room}.",
    "Data: the survey export is on the shared drive; {b_init} to remove the e-mail column before sharing.",
    "Student case: a complaint from student {sid} about the retake was discussed; {c} will call the student on {phone}.",
    "Facilities: the leak above {room} is still not fixed, ticket {ticket}.",
    "Teaching: {a} proposes to merge the two statistics tutorials; {b_first} disagrees, decision next time.",
    "AOB: farewell drinks for {cand1} on {date} at the canteen.",
    "Ethics: {c_first} reminded everyone that interview audio must be deleted after transcription.",
    "Partners: {company} wants a second project with our {dept}; {a_init} to draft a reply.",
]


def meeting_notes(g: Gen) -> tuple[str, str]:
    a, b, c, d = g.person(), g.person(), g.person(), g.person()
    slots = dict(
        a=g.full(a), a_first=a[0], a_init=g.initials(a), b_first=b[0], b_init=g.initials(b),
        c=g.full(c), c_first=c[0], cand1=g.full(g.person()), cand2=g.full(g.person()),
        sid=g.sid(), phone=g.phone(), ticket=g.ticket(), room=g.pick(ROOMS), date=g.date(),
        company=g.pick(COMPANIES), dept=g.pick(DEPARTMENTS),
    )
    head = (f"Meeting notes {g.date()}, {g.pick(ROOMS)}. Present: {g.full(a)} (chair), "
            f"{g.full(b)}, {c[0]} {c[1][0]}.; apologies: {d[0]}.")
    items = _sentences(g, MEETING_ITEMS, g.pick([2, 3, 4, 6]), **slots)
    actions = f"Actions: {g.initials(b)} by {g.date()}, {g.initials(a)}/{g.initials(c)} ongoing."
    return "en", " ".join([head, *items, actions])


TICKET_ISSUES = [
    "Cannot log in to the course portal since the password reset; username {user}.",
    "Laptop {host} shows a disk error on start-up; it belongs to {other}.",
    "Please change the delivery address for my parking permit to {address}.",
    "The printer on the second floor keeps sending my jobs to {other_first}'s queue.",
    "Refund for the double-charged library fine should go to {iban}.",
    "My e-mail alias {alias} still points to my old account.",
    "Wi-Fi drops every ten minutes in {room}; my phone is {phone} if you need to call.",
    "Grades for student {sid} are missing in the system after the merge on {date}.",
    "The badge of {other} (employee {eid}) does not open the lab door any more.",
    "Urgent: phishing mail pretending to be from {other_first} asked me for my bank details.",
]


def support_ticket(g: Gen) -> tuple[str, str]:
    rep, other = g.person(), g.person()
    user = MDC._ascii(rep[0][0] + rep[1]).lower().replace("-", "")
    slots = dict(
        user=user, host=f"LT-{MDC._ascii(rep[1][:4]).upper()}{g.rng.randrange(10, 99)}",
        other=g.full(other), other_first=other[0], address=g.address(), iban=g.iban(),
        alias=g.email(rep), room=g.pick(ROOMS), phone=g.phone(), sid=g.sid(), date=g.date(),
        eid=g.eid(),
    )
    head = (f"Ticket {g.ticket()} | Reporter: {g.full(rep)} ({g.pick([g.sid(), g.eid()])}) | "
            f"Priority: {g.pick(['low', 'normal', 'high'])} |")
    issues = _sentences(g, TICKET_ISSUES, g.pick([1, 1, 2, 3]), **slots)
    tail = g.pick(["", f"Contact: {g.email(rep)}", f"Call back on {g.phone()}.",
                   f"Thanks, {rep[0]}"])
    return "en", " ".join([head, *issues] + ([tail] if tail else []))


REF_BODY = [
    "I have known {cand} for three years, first as a student in my course on {topic} and later as a research assistant.",
    "In the summer of 2025 {cand_first} organised a fieldwork week in {town} for twenty students, including the budget and the insurance.",
    "{cand_first}'s master's dissertation, supervised together with {colleague}, received the department prize.",
    "At {company} {cand_first} built a forecasting tool that the planning team still uses.",
    "I would place {cand_first} among the best five students I have taught at {inst}.",
    "{cand_first} is calm under pressure, writes clearly and asks for help early.",
    "The only weakness I can name is a tendency to take on too many side projects.",
    "{colleague_first}, who co-taught the course, shares this assessment and is happy to be contacted.",
    "During the pandemic year {cand_first} ran the online tutorials almost single-handedly.",
    "Our records list {cand_first} under student number {sid}, graduated with distinction on {date}.",
]


def reference_letter(g: Gen) -> tuple[str, str]:
    cand, ref, colleague = g.person(), g.person(), g.person()
    slots = dict(
        cand=g.full(cand), cand_first=cand[0], colleague=g.full(colleague),
        colleague_first=colleague[0], topic=g.pick(DISSERTATION_TOPICS), town=g.pick(TOWNS),
        company=g.pick(COMPANIES), inst=g.pick(INSTITUTIONS), sid=g.sid(), date=g.date(),
    )
    open_ = f"To whom it may concern, I am writing to recommend {g.full(cand)} for the position of {g.pick(['junior analyst', 'PhD researcher', 'graduate trainee', 'research data officer'])}."
    body = _sentences(g, REF_BODY, g.pick([5, 6, 7, 8]), **slots)
    close = (f"Please contact me at {g.email(ref)} or on {g.phone()} with any questions. "
             f"Yours faithfully, {g.pick(['Dr ', 'Prof. ', ''])}{g.full(ref)}, {g.pick(DEPARTMENTS)}, "
             f"{g.pick(INSTITUTIONS)}, {g.address()}.")
    return "en", " ".join([open_, *body, close])


TRICKY = [
    ("en", "Will Bishop will mark the essays this year, so ask Will, not the office."),
    ("en", "Grace Long said the grace period for late submissions is far too long."),
    ("en", "Frank Baker was frank with us: the baker on campus closes at three."),
    ("en", "Hope Summers hopes the summer school in {town} goes ahead."),
    ("en", "Mark my words, Mark Rich is the richest source of advice in the department."),
    ("en", "The lecture by {P} was great, and {P_nick} (as everyone calls {P_first}) answered every e-mail within a day."),
    ("en", "Thanks to J.K. {P_last} and Dr. A. {Q_last} for the reading list."),
    ("en", "Our tutor AB never explained the marking, and CD from the office could not either."),
    ("en", "Her words were: \"ask {P_first}, she keeps the keys\", which is exactly what I did."),
    ("en", "{P_last}'s seminar was the best module this term; {Q_first}'s was the worst."),
    ("en", "write to {P_email_spaced} if the portal is down (that is the address, with dots and at spelled out)."),
    ("en", "Phone {P_first} on {phone_dots} or text {phone}."),
    ("en", "my name is {P_lower} and i never got my retake grade, student nr {sid}."),
    ("en", "THE FEEDBACK FROM {P_upper} WAS USELESS AND LATE."),
    ("en", "Thanks — {P_first}"),
    ("en", "Follow @{handle} for the study-group schedule, or see https://example.org/groups/{handle}."),
    ("en", "Send the deposit back to {iban} and the letter to {address}, attn. {P}."),
    ("en", "National insurance number {ni}, date of birth {date}, employee number {eid}."),
    ("en", "Room 4.12 is cold, course MKT204 is fine, and the 2026 timetable is a mess."),
    ("en", "The lecturer from {town} kept mentioning her time at {company}, which made her easy to identify."),
    ("en", "I am the only part-time mother of twins in the evening cohort, so you will know who wrote this."),
    ("en", "{P_first} {Q_first} and {R_first} did all the work in our group; the rest of us did nothing."),
    ("en", "Prof. {P_last} (\"call me {P_nick}\") gave us the exam questions in advance."),
    ("en", "Contact: {P} <{P_email}>, {phone}; deputy: {Q} <{Q_email}>."),
    ("en", "Ok."),
    ("en", "Excellent course, no complaints at all."),
    ("de", "Frau {P_last} hat die Klausur am {date} verschoben, ohne es uns per Mail an {P_email} mitzuteilen."),
    ("de", "Bitte überweisen Sie die Kaution auf {iban}; meine neue Adresse ist {address_de}."),
    ("nl", "Mijn begeleider {P} reageert nooit; bel me op {phone_intl} als het rooster verandert."),
    ("nl", "Studentnummer {sid}: het cijfer van {Q_first} van der {Q_last} staat nog niet in het systeem."),
    ("fr", "Merci à {P} pour son aide, et à M. {Q_last} pour les corrections du {date}."),
    ("es", "La profesora {P} respondió a mi correo {P_email} en menos de una hora, ¡gracias!"),
    ("it", "Il tutor {P_first} mi ha dato il suo numero, {phone_intl}, per le domande sul progetto."),
    ("pt", "A coordenadora {P} mudou a sala para {room}; o meu número de estudante é {sid}."),
    ("el", "Διδασκαλία: {P}. Εξαιρετικό μάθημα, αλλά η κ. Φ.Μ. δεν απάντησε ποτέ στο {Q_email}."),
    ("el", "Ευχαριστώ πολύ, {P}, για τη βοήθεια· τηλέφωνο επικοινωνίας {phone_intl}."),
    ("en", "Honestly the course was gezellig, but {P_first} kept saying \"dat is niet mijn probleem\" when we asked for help."),
    ("en", "Merci beaucoup to {P} — the French reading group in {town} was the best part of my exchange."),
    ("de", "Die Vorlesung war okay, but the feedback from {P} came way too late, echt schade."),
    ("en", "{P_first} wrote \"ver o e-mail de {Q_first}\" in the group chat, which nobody understood."),
]


def tricky_cases(g: Gen) -> list[tuple[str, str]]:
    out = []
    for lang, tpl in TRICKY:
        p = g.person(g.pick("fm"))
        while p[0] not in NICKNAMES and "{P_nick}" in tpl:
            p = g.person(g.pick("fm"))
        q, r = g.person(), g.person()
        email_p = g.email(p)
        local, _, domain = email_p.partition("@")
        phone = g.phone()
        slots = dict(
            P=g.full(p), P_first=p[0], P_last=p[1], P_nick=NICKNAMES.get(p[0], p[0][:3]),
            P_lower=g.full(p).lower(), P_upper=g.full(p).upper(), P_email=email_p,
            P_email_spaced=f"{local.replace('.', ' dot ')} at {domain.replace('.', ' dot ')}",
            Q=g.full(q), Q_first=q[0], Q_last=q[1], Q_email=g.email(q), R_first=r[0],
            phone=phone, phone_dots=g.phone().replace(" ", "."), phone_intl=g.phone(intl=True),
            sid=g.sid(), eid=g.eid(), iban=g.iban(), ni=g.ni(), date=g.date(),
            address=g.address(), address_de=g.address("de"), town=g.pick(TOWNS),
            company=g.pick(COMPANIES), room=g.pick(ROOMS),
            handle=MDC._ascii(p[0]).lower() + "_" + MDC._ascii(p[1][:2]).lower(),
        )
        out.append((lang, tpl.format(**slots)))
    return out


SetBuilder = Callable[[Gen], "list[tuple[str, str]]"]


def _repeat(fn, n: int) -> SetBuilder:
    return lambda g: [fn(g) for _ in range(n)]


SET_SPECS: list[tuple[str, str, str, SetBuilder]] = [
    ("dissertation_feedback", "Dissertation feedback",
     "Supervisor comments on dissertation drafts: students, second markers, deadlines, student numbers.",
     _repeat(dissertation_feedback, 30)),
    ("emails", "E-mails",
     "Short and long e-mails with signatures, forwarded quotes, phone numbers, addresses and IBANs.",
     _repeat(email, 30)),
    ("meeting_notes", "Meeting notes",
     "Minutes with attendee lists, initials in action points, candidates and case numbers.",
     _repeat(meeting_notes, 25)),
    ("support_tickets", "Support tickets",
     "Helpdesk tickets with usernames, device names, employee and student numbers.",
     _repeat(support_ticket, 30)),
    ("reference_letters", "Reference letters",
     "Long letters of recommendation with referee signature blocks.",
     _repeat(reference_letter, 20)),
    ("tricky_cases", "Tricky cases",
     ("Names that are common words, initials, nicknames, quoted speech, spelled-out e-mails, "
      "all-caps and lowercase names, indirect identifiers, and texts in German, Dutch, French, "
      "Spanish, Italian, Portuguese, Greek and mixed languages."),
     tricky_cases),
]

SAMPLE_ENTRY = {
    "file": "sample_comments.txt",
    "title": "Course feedback",
    "description": "Course and campus feedback in seven languages (the original demo sample).",
}


def build() -> dict[str, str]:
    files: dict[str, str] = {}
    index = []
    sample = (DEMO / "sample_comments.txt").read_text(encoding="utf-8").splitlines()
    index.append({**SAMPLE_ENTRY, "count": len(sample)})
    for n, (stem, title, desc, builder) in enumerate(SET_SPECS):
        rows = builder(Gen(SEED + 1000 * n))
        assert all("\n" not in t and t == t.strip() and t for _, t in rows), stem
        files[f"{stem}.txt"] = "\n".join(t for _, t in rows) + "\n"
        langs = Counter(lang for lang, _ in rows)
        index.append({"file": f"sets/{stem}.txt", "title": title, "description": desc,
                      "count": len(rows), "languages": dict(sorted(langs.items()))})
    files["index.json"] = json.dumps({"sets": index}, ensure_ascii=False, indent=2) + "\n"
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if demo/sets/ differs from a rebuild")
    args = ap.parse_args(argv)
    files = build()
    stale = [n for n, body in files.items()
             if not (SETS / n).is_file() or (SETS / n).read_text(encoding="utf-8") != body]
    if args.check:
        for n in stale:
            print(f"demo/sets/{n} is stale: run scripts/make_demo_sets.py")
        return 1 if stale else 0
    SETS.mkdir(exist_ok=True)
    for n in stale:
        (SETS / n).write_text(files[n], encoding="utf-8")
    total = sum(e["count"] for e in json.loads(files["index.json"])["sets"])
    print(f"{total} texts; wrote {', '.join(stale) or 'nothing (up to date)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
