"""
pole.py: hold a constant voltage for a few seconds (manual stress test).
Uses the same VISA connection as the main app. Fixed for the 2450: the current
limit command is :SOUR:VOLT:ILIM (the old :SENS:CURR:PROT is a 2400 command).
"""
import time
import pyvisa

RESOURCE = 'USB0::0x05E6::0x2450::04448984::INSTR'
VOLTAGE = 2.0          # V
CURRENT_LIMIT = 0.001  # A
SECONDS = 5

rm = pyvisa.ResourceManager()
smu = rm.open_resource(RESOURCE)

smu.write('*RST')
smu.write(':SOUR:FUNC VOLT')
smu.write(':SOUR:VOLT:RANG 20')
smu.write(f':SOUR:VOLT:ILIM {CURRENT_LIMIT}')
smu.write(f':SOUR:VOLT:LEV {VOLTAGE}')

print(f"Applying {VOLTAGE:+} V for {SECONDS} seconds (limit {CURRENT_LIMIT} A)...")
smu.write(':OUTP ON')
time.sleep(SECONDS)
smu.write(':SOUR:VOLT:LEV 0')
smu.write(':OUTP OFF')
print("Done! Voltage stopped.")

smu.close()
