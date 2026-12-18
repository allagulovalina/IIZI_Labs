"""Измерение ресурсов Windows без внешних пакетов: RAM, загрузка CPU, память процесса, VRAM и загрузка GPU."""
import ctypes
import subprocess
import threading
import time
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)


class MEMSTATUS(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.CloseHandle.argtypes = [wintypes.HANDLE]
psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]


def ram_used_gb():
    m = MEMSTATUS()
    m.dwLength = ctypes.sizeof(m)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return (m.ullTotalPhys - m.ullAvailPhys) / 1024 ** 3


def proc_mem_gb(pid):
    """Рабочий набор (WorkingSet) и приватная память процесса, ГБ."""
    h = k32.OpenProcess(0x1000 | 0x0010, False, pid)   # QUERY_LIMITED_INFORMATION | VM_READ
    if not h:
        return None, None
    try:
        c = PMC()
        c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return None, None
        return c.WorkingSetSize / 1024 ** 3, c.PrivateUsage / 1024 ** 3
    finally:
        k32.CloseHandle(h)


def _times():
    i, k, u = (wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME())
    k32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    f = lambda x: (x.dwHighDateTime << 32) | x.dwLowDateTime
    return f(i), f(k), f(u)


class CpuMeter:
    """Загрузка CPU, %, между двумя вызовами sample()."""
    def __init__(self):
        self.prev = _times()

    def sample(self):
        cur = _times()
        di, dk, du = (cur[j] - self.prev[j] for j in range(3))
        self.prev = cur
        tot = dk + du
        return 100.0 * (1 - di / tot) if tot else 0.0


def gpu():
    """(VRAM использовано, МиБ; загрузка GPU, %) по nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().split(",")
        return float(out[0]), float(out[1])
    except Exception:
        return None, None


def snapshot(cpu, pid=None):
    vram, gutil = gpu()
    ws, priv = proc_mem_gb(pid) if pid else (None, None)
    return {"ram_used_gb": ram_used_gb(), "cpu_pct": cpu.sample(), "vram_mib": vram, "gpu_pct": gutil,
            "proc_ws_gb": ws, "proc_private_gb": priv}


def idle_snapshot(pid=None, seconds=3):
    """Усреднённое состояние покоя за несколько секунд."""
    cpu = CpuMeter()
    time.sleep(1)
    cpu.sample()
    vals = []
    for _ in range(seconds):
        time.sleep(1)
        vals.append(snapshot(cpu, pid))
    return mean_of(vals)


def mean_of(vals):
    out = {}
    for k in vals[0]:
        xs = [v[k] for v in vals if v[k] is not None]
        out[k] = sum(xs) / len(xs) if xs else None
    return out


def max_of(vals):
    return {k: max((v[k] for v in vals if v[k] is not None), default=None) for k in vals[0]}


class Sampler(threading.Thread):
    """Фоновый сбор измерений раз в секунду."""
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.vals, self._stop_evt = pid, [], threading.Event()
        self.cpu = CpuMeter()

    def run(self):
        time.sleep(0.5)
        self.cpu.sample()
        while not self._stop_evt.wait(1.0):
            self.vals.append(snapshot(self.cpu, self.pid))

    def stop(self):
        self._stop_evt.set()
        self.join()
        return self.vals
