#ifndef CARM_X86_AMX_H
#define CARM_X86_AMX_H

#define CARM_AMX_BF16_INT8 1u
#define CARM_AMX_FP16 2u

/* Linux grants XTILEDATA permission to the process; threads created afterwards
 * inherit it. Check the hardware and OS state before requesting permission so
 * an explicitly selected but unsupported ISA cannot execute a tile instruction. */
#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>

static inline int carm_enable_amx(unsigned int features)
{
    unsigned int eax, ebx, ecx, edx;
    unsigned int xcr0_low, xcr0_high;
    const unsigned int tile = 1u << 24;
    const unsigned int tile_state = (1u << 17) | (1u << 18);

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || !(ecx & (1u << 27)))
        return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) || !(edx & tile))
        return 0;
    if ((features & CARM_AMX_BF16_INT8) && (edx & ((1u << 22) | (1u << 25))) != ((1u << 22) | (1u << 25)))
        return 0;
    if ((features & CARM_AMX_FP16) && (!__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx) || !(eax & (1u << 21))))
        return 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
    if ((xcr0_low & tile_state) != tile_state)
        return 0;

    /* ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18. */
    return syscall(SYS_arch_prctl, 0x1023, 18UL) == 0;
}
#else
static inline int carm_enable_amx(unsigned int features)
{
    (void) features;
    return 0;
}
#endif

#endif
