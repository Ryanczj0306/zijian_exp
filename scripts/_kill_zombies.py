import psutil, os, signal
me = os.getpid()
for p in psutil.process_iter(['pid', 'name']):
    if p.info['name'] == 'python.exe' and p.pid != me:
        try:
            mem = p.memory_info().rss / 1024**2
            if mem > 500:  # > 500MB
                print(f"Killing PID {p.pid}: {mem:.0f}MB")
                p.kill()
            else:
                print(f"Keeping PID {p.pid}: {mem:.0f}MB")
        except Exception as e:
            print(f"Skip {p.pid}: {e}")
print("Done")
