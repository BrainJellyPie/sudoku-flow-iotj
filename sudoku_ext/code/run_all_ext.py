"""Runs all further studies with two single-thread workers, after ../../sudoku/code/run_all_sudoku_experiments.py has finished.
Each task is (name, command, prerequisites); finished tasks leave a marker in ../log/done. With "list" as argument, the commands are printed in order and not run."""
import os, subprocess, sys, threading, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DONE = f'{R}/log/done'; T = []; A3 = [(d, s) for s in (0, 1, 2) for d in ('lcl', 'goi', 'heat')]
def add(c, *d, name=None): n = name or c.replace('.py', '').translate(str.maketrans(' ,=', '___')); T.append((n, c, d)); return n
for d, s in A3:
    for k in ('table', 'before', 'boot', 'matched'): add(f'reuse.py {k} {s} {d}')
    a = add(f'ext2.py cflow {s} {d}'); b = add(f'ext2.py season {s} {d}'); add(f'ext2.py cextra {s} {d}', a); add(f'ext2.py seasonx {s} {d}', b); add(f'ext2.py gboot {s} {d}', a)
    add(f'ext3.py other {s} {d}'); add(f'ext3.py pooled {s} {d}', a, b); add(f'ext3.py gmany {s} {d}', a, b)
for s in (0, 1, 2): add(f'reuse.py abl {s} lcl'); add(f'ext3.py zipc {s} goi')
add('ext3.py zipf 0 goi')
for s in (0, 1): add(f'ext.py noise {s} lcl')
add('NOGEN=1 ext.py coarse 0 lcl'); add('ext3.py gcoarse 0 lcl', *[add(f'Q={q} ext.py coarse 0 lcl') for q in (1, 5, 10)])
for w in ('0', '0.6'): add(f'GW={w} ext.py guide 0 lcl')
add('TAG=w0 GW=0 ext3.py cguide 0 lcl'); add('TAG=w6 GW=0.6 ext3.py cguide 0 lcl'); add('TAG=w6 GW=0.6 ext3.py oguide 0 lcl'); add('TAG=8 NN=8 ext3.py size2 0 lcl'); add('TAG=128 NN=128 ext3.py size2 0 lcl'); add('ext2.py month 0 lcl'); add('ext2.py mixnoise 0 lcl')
for d in ('lcl', 'goi', 'heat'):
    add(f'ext2.py multi 0 {d}'); m = add(f'ext2.py mia2 0 {d}'); add(f'ext2.py div 0 {d}'); add(f'ext2.py ctx 0 {d}'); add(f'ext3.py attack 0 {d}'); add(f'ext3.py misc 0 {d}', m, f'ext2_cflow_0_{d}')
for d in ('goi', 'heat'): add(f'ext3.py nctrain 0 {d}')
for d in ('lcl', 'goi'): add(f'ext3.py altcorr 0 {d}', f'ext2_season_0_{d}')
P = []; K = []
for s in (0, 1, 2):
    c = add(f'DRAW=1 ext.py calib {s} lcl'); K.append(c)
    P += [add(('' if s == 0 else 'SKIP=ours,hotdeck,joint ') + f'PART=a ext.py growth {s} lcl'), add(f'PART=b ext.py growth {s} lcl'), add(f'PART=c ext.py growth {s} lcl'), add(f'PART=d ext.py growth {s} lcl'), add(('SKIP=ours ' if s == 0 else '') + f'PART=e ext.py growth {s} lcl', c)]
f = add('fullgrid.py', *P); add('ppgrid.py', f); add('voltage_map.py', *K)
names = {t[0] for t in T}; assert all(d in names for t in T for d in t[2])
lock = threading.Lock(); run, fail = set(), set(); ok = lambda n: os.path.exists(f'{DONE}/{n}')
def command(c): w = c.split(); k = next(i for i, x in enumerate(w) if x.endswith('.py')); return ('env ' + ' '.join(w[:k]) + ' ' if k else '') + 'python3 ' + ' '.join(w[k:])
def worker():
    while True:
        with lock:
            t = next((t for t in T if not ok(t[0]) and t[0] not in run and all(ok(d) for d in t[2])), None)
            if t: run.add(t[0])
        if t is None:
            if all(ok(t[0]) or t[0] in run for t in T) or not any(t[0] in run and not ok(t[0]) and t[0] not in fail for t in T): return
            time.sleep(5); continue
        t0 = time.time(); r = subprocess.run(f'. ../../sudoku/code/env.sh; {command(t[1])}', shell=True, cwd=f'{R}/code', stdout=open(f'{R}/log/{t[0]}.txt', 'w'), stderr=subprocess.STDOUT).returncode
        print(time.strftime('%H:%M:%S'), t[0], 'ok' if r == 0 else f'FAILED {r}', f'{time.time() - t0:.0f}s', flush=True); open(f'{DONE}/{t[0]}', 'w').close() if r == 0 else fail.add(t[0])
if __name__ == '__main__':
    if sys.argv[1:] == ['list']: print('\n'.join(command(t[1]) for t in T)); sys.exit()
    os.makedirs(DONE, exist_ok=True); W = [threading.Thread(target=worker) for _ in range(2)]; [w.start() for w in W]; [w.join() for w in W]; print('finished, failed tasks:', sorted(fail))
