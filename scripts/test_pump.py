"""Suction pump on/off test for the myCobot 280 M5.

The pump is wired to the Basic's GPIO pins (active low):
    pump pin  (default 5): 0 = pump ON,  1 = pump OFF
    valve pin (default 2): 0 = valve OPEN (release suction), 1 = valve CLOSED

The arm does not move. Watch/listen to the pump while it runs; put a finger
over the suction cup during the ON phase to feel the vacuum.

Run with the media-cog env (arm on external power, Transponder > USB UART):
    D:\\miniconda3\\envs\\media-cog\\python.exe scripts/test_pump.py [--port COM13] [--on 3] [--cycles 2]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from pymycobot import MyCobot280  # noqa: E402

from team.config import resolve_port  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:5.1f}s] {msg}", flush=True)


def pump_on(mc, pump_pin):
    mc.set_basic_output(pump_pin, 0)


def pump_off(mc, pump_pin, valve_pin, release=1.0):
    mc.set_basic_output(pump_pin, 1)
    time.sleep(0.05)
    mc.set_basic_output(valve_pin, 0)  # open valve so the object drops
    time.sleep(release)
    mc.set_basic_output(valve_pin, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="default: config/local.toml or auto-detect")
    ap.add_argument("--pump-pin", type=int, default=5)
    ap.add_argument("--valve-pin", type=int, default=2)
    ap.add_argument("--on", type=float, default=3.0, help="seconds the pump stays on")
    ap.add_argument("--cycles", type=int, default=2)
    args = ap.parse_args()

    mc = MyCobot280(resolve_port(args.port), 115200)
    time.sleep(0.5)
    if mc.is_controller_connected() != 1:
        raise SystemExit("Atom not connected - check power and Transponder > USB UART mode.")

    try:
        log("set known state: pump OFF, valve CLOSED")
        mc.set_basic_output(args.pump_pin, 1)
        mc.set_basic_output(args.valve_pin, 1)
        time.sleep(2)
        for i in range(1, args.cycles + 1):
            log(f"cycle {i}: pump ON  (pin {args.pump_pin} -> 0) for {args.on:.0f}s")
            pump_on(mc, args.pump_pin)
            time.sleep(args.on)
            log(f"cycle {i}: pump OFF (pin {args.pump_pin} -> 1), valve open 1s (pin {args.valve_pin} -> 0 -> 1)")
            pump_off(mc, args.pump_pin, args.valve_pin)
            time.sleep(2)
    except KeyboardInterrupt:
        log("Ctrl+C")
    finally:
        mc.set_basic_output(args.pump_pin, 1)
        mc.set_basic_output(args.valve_pin, 1)
        log("done: pump OFF, valve CLOSED")
        mc._serial_port.close()


if __name__ == "__main__":
    main()
