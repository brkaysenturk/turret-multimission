"""
================================================================================
MODUL: CAPRAZ PLATFORM STM32F401RE ARM GCC DERLEME YARDIMCISI (BUILD FIRMWARE)
================================================================================
ARM GCC arac zincirini otomatik kesfederek birlesik STM32F401RE gomulu
yazilimini (.elf, .bin, .hex) derler ve baglar.
================================================================================
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def find_arm_gcc_toolchain() -> Tuple[str, str, str]:
    """
    Tasınabilir ARM GCC toolchain kesfi:
    1. ARM_GCC_BIN ortam degiskeni (dizin veya dogrudan gcc ikilisi)
    2. Sistem PATH uzerinde arm-none-eabi-gcc
    3. Windows'ta C:\\ST\\STM32CubeIDE* altindaki gomulu gnu-tools-for-stm32 dizini
    """
    exe_suffix = ".exe" if os.name == "nt" else ""
    gcc_name = f"arm-none-eabi-gcc{exe_suffix}"
    objcopy_name = f"arm-none-eabi-objcopy{exe_suffix}"
    size_name = f"arm-none-eabi-size{exe_suffix}"

    def _from_dir(bin_dir: Path) -> Tuple[str, str, str] | None:
        cc = bin_dir / gcc_name
        objcopy = bin_dir / objcopy_name
        size = bin_dir / size_name
        if cc.is_file() and objcopy.is_file() and size.is_file():
            return str(cc), str(objcopy), str(size)
        return None

    env_val = os.environ.get("ARM_GCC_BIN", "").strip()
    if env_val:
        env_path = Path(env_val)
        candidate_dir = env_path.parent if env_path.is_file() else env_path
        found = _from_dir(candidate_dir)
        if found:
            return found

    which_cc = shutil.which("arm-none-eabi-gcc")
    if which_cc:
        found = _from_dir(Path(which_cc).resolve().parent)
        if found:
            return found

    if os.name == "nt":
        st_root = Path(r"C:\ST")
        if st_root.is_dir():
            candidates = sorted(
                st_root.glob("STM32CubeIDE*/STM32CubeIDE/plugins/*gnu-tools-for-stm32*/tools/bin"),
                reverse=True,
            )
            for cand in candidates:
                found = _from_dir(cand)
                if found:
                    return found

    raise FileNotFoundError(
        "arm-none-eabi-gcc toolchain bulunamadi. "
        "Lutfen 'gcc-arm-none-eabi' aracini PATH'e ekleyin, STM32CubeIDE kurun "
        "veya ARM_GCC_BIN ortam degiskenini tools/bin dizinine ayarlayin."
    )


def main() -> int:
    try:
        cc, objcopy, size = find_arm_gcc_toolchain()
    except FileNotFoundError as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1

    repo_root = Path(__file__).resolve().parents[1]
    stm_dir = repo_root / "stm32"
    build_dir = stm_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    includes = [
        f"-I{stm_dir / 'Core' / 'Inc'}",
        f"-I{stm_dir / 'Drivers' / 'STM32F4xx_HAL_Driver' / 'Inc'}",
        f"-I{stm_dir / 'Drivers' / 'STM32F4xx_HAL_Driver' / 'Inc' / 'Legacy'}",
        f"-I{stm_dir / 'Drivers' / 'CMSIS' / 'Device' / 'ST' / 'STM32F4xx' / 'Include'}",
        f"-I{stm_dir / 'Drivers' / 'CMSIS' / 'Include'}",
    ]

    cflags_base = [
        "-mcpu=cortex-m4", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-mthumb",
        "-DSTM32F401xE", "-DUSE_HAL_DRIVER",
        "-O2", "-Wall", "-fdata-sections", "-ffunction-sections",
    ]

    core_sources = [
        stm_dir / "Core" / "Src" / "main.c",
        stm_dir / "Core" / "Src" / "fcs_comm.c",
        stm_dir / "Core" / "Src" / "flywheel_solenoid.c",
        stm_dir / "Core" / "Src" / "luna_read.c",
        stm_dir / "Core" / "Src" / "servo_driver.c",
        stm_dir / "Core" / "Src" / "stm32f4xx_it.c",
        stm_dir / "Core" / "Src" / "stm32f4xx_hal_msp.c",
        stm_dir / "Core" / "Src" / "system_stm32f4xx.c",
        stm_dir / "Core" / "Src" / "sysmem.c",
        stm_dir / "Core" / "Src" / "syscalls.c",
        stm_dir / "Core" / "Startup" / "startup_stm32f401retx.s",
    ]

    hal_sources = sorted((stm_dir / "Drivers" / "STM32F4xx_HAL_Driver" / "Src").glob("*.c"))
    sources = core_sources + hal_sources

    objects = []
    print(f"Using toolchain: {cc}")
    print(f"Compiling {len(sources)} source files for Unified Turret STM32...")
    for src in sources:
        obj = build_dir / (src.stem + ".o")
        objects.append(obj)
        extra = ["-Werror"] if src.parent == (stm_dir / "Core" / "Src") else []
        cmd = [cc] + cflags_base + extra + includes + ["-c", str(src), "-o", str(obj)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"Error compiling {src.name}:")
            print(res.stderr)
            return 1

    ldscript = str(stm_dir / "STM32F401RETX_FLASH.ld")
    elf_file = build_dir / "turret_multimission.elf"
    map_file = build_dir / "turret_multimission.map"
    bin_file = stm_dir / "turret_multimission.bin"
    hex_file = stm_dir / "turret_multimission.hex"

    ldflags = [
        "-mcpu=cortex-m4", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-mthumb",
        f"-T{ldscript}",
        f"-Wl,-Map={map_file},--cref",
        "-Wl,--gc-sections",
        "-static",
        "--specs=nano.specs",
        "-lc", "-lm", "-lnosys",
    ]

    print("Linking ELF...")
    link_cmd = [cc] + [str(o) for o in objects] + ldflags + ["-o", str(elf_file)]
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Linker error:")
        print(res.stderr)
        return 1

    print("Generating BIN and HEX...")
    subprocess.run([objcopy, "-O", "binary", str(elf_file), str(bin_file)], check=True)
    subprocess.run([objcopy, "-O", "ihex", str(elf_file), str(hex_file)], check=True)

    print("\nFirmware Size:")
    subprocess.run([size, str(elf_file)])

    print("\nSUCCESS! Created:")
    print(f"  BIN: {bin_file}")
    print(f"  HEX: {hex_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

