"""Trains all networks and runs the main comparison with two single-thread workers. Each task is (name, command, prerequisites); finished tasks leave a marker in ../log/done."""
import subprocess, os, time, sys, threading
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DONE = f'{R}/log/done'; os.makedirs(DONE, exist_ok=True); T = []
def add(n, c, *d): T.append((n, c, d))
P = 'python3 run_sudoku.py '; X = 'python3 extra.py '
Q = 'env COMPILE=1 python3 run_sudoku.py '; Y = 'env COMPILE=1 python3 extra.py '
def core(s, ds):
    for d in ds:
        arms = ('ours', 'free', 'log', 'nocross') if d == 'lcl' else ('ours', 'free')
        for a in arms: add(f't_{d}_{a}_{s}', P + f'train {d} {s} {a}')
        add(f'g_{d}_{s}', Q + f'gen {d} {s}', *[f't_{d}_{a}_{s}' for a in arms], 'guide'); add(f'e_{d}_{s}', P + f'eval {d} {s}', f'g_{d}_{s}')
add('feeder', 'python3 grid.py'); add('guide', 'python3 tune_guidance.py', 't_lcl_ours_0')
core(0, ['lcl']); add('x_grid_0', Y + 'grid 0', 't_lcl_ours_0', 't_lcl_free_0', 'guide', 'feeder'); core(0, ['goi', 'heat'])
add('x_size_0', X + 'size 0', 't_lcl_ours_0', 'guide')
for s in (1, 2):
    core(s, ['lcl', 'goi', 'heat'])
for s in (1, 2): add(f'x_grid_{s}', Y + f'grid {s}', f't_lcl_ours_{s}', f't_lcl_free_{s}', 'guide', 'feeder')
for s in (0, 1, 2):
    for d in ('lcl', 'goi', 'heat'): add(f'c_{d}_{s}', f'python3 copy_test.py {d} {s}', f'g_{d}_{s}')
lock = threading.Lock(); run = set(); ok = lambda n: os.path.exists(f'{DONE}/{n}')
def worker(i):
    while True:
        with lock:
            t = next((t for t in T if not ok(t[0]) and t[0] not in run and all(ok(d) for d in t[2])), None)
            if t: run.add(t[0])
        if t is None:
            if not any(n in run and not ok(n) and n not in fail for n, *_ in T): return        # nothing is running that another task waits for
            time.sleep(10); continue
        t0 = time.time(); r = subprocess.run(f'. ./env.sh; exec {t[1]}', shell=True, cwd=f'{R}/code', stdout=open(f'{R}/log/{t[0]}.txt', 'w'), stderr=subprocess.STDOUT).returncode
        print(time.strftime('%H:%M:%S'), t[0], 'ok' if r == 0 else f'FAILED {r}', f'{time.time() - t0:.0f}s', flush=True)
        if r == 0: open(f'{DONE}/{t[0]}', 'w').close()
        else: fail.add(t[0])
fail = set()
W = [threading.Thread(target=worker, args=(i,)) for i in range(2)]; [w.start() for w in W]; [w.join() for w in W]; print('ALL DONE', fail)
