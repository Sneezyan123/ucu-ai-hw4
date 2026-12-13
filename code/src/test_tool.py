from tool import extract_code, parse_text_answer, run_program

CASES = {
    "answer = 926 / 1000": "463/500", "answer = 1.012 / 1000": "0.001012", "answer = 988.3 * 1000": "988300",
    "answer = 10 / 2": "5", "answer = 28.26 - 20.8": "7.46", "answer = round(1250, -2)": "1300",
    "answer = round(1582 / 1000) * 1000": "2000", "answer = (32 % 3) / 3": "2/3", "answer = 7**3 - 18": "325",
    "import math\nanswer = math.gcd(30, 36)": "6", "answer = sum(1 for n in [372, 215] if n % 2 == 0)": "1",
    "a = 5\na += 7\nprint(a / 4)": "3", "answer = 35 / (20 / 100)": "175", "answer = 350 * 0.2": "70",
    "from fractions import Fraction\nanswer = Fraction(6, 4)": "3/2", "answer = math.sqrt(256)": "16",
    "answer = 45 // math.gcd(45, 120)": "3", "answer = 3.4 + 9.8": "13.2",
    "a = 49\nanswer = a ** 0.5": "7", "answer = 27 ** (1 / 3)": "3", "answer = 2.5 ** 2": "6.25", "d = 39\ns = d / 3": "13",
}
BAD = ["while True: pass", "answer = 9**9**9", "__import__('os')", "answer = ().__class__", "open('x')",
       "answer = 'a' * 10**9", "answer = 1/0", "answer = 2 ** 0.5", "def f(): pass", "answer = sum(range(10**9))"]
TEXT = {"Відповідь: 17,70": "17.7", "Отже 5.\n**Відповідь:** 1 220 грн": "1220", "Відповідь: 18/20": "9/10",
        "= 12": "12", "немає": None, "Відповідь: 463/500": "463/500"}

for src, want in CASES.items():
    got = run_program(src)
    assert got == (want, None), (src, got, want)
for src in BAD:
    assert run_program(src)[0] is None, src
for t, want in TEXT.items():
    assert parse_text_answer(t) == want, (t, parse_text_answer(t))
assert extract_code("так\n```python\nanswer = 1\n```\n") == "answer = 1"
print("tool tests passed")
