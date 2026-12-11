#define _GNU_SOURCE
#include <cpuid.h>
#include <sched.h>
#include <stdio.h>

int main(void)
{
    cpu_set_t allowed;
    unsigned int eax, ebx, ecx, edx;
    const char *types[CPU_SETSIZE] = {0};

    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        perror("sched_getaffinity");
        return 1;
    }

    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed))
            continue;

        cpu_set_t singleton;
        CPU_ZERO(&singleton);
        CPU_SET(cpu, &singleton);
        if (sched_setaffinity(0, sizeof(singleton), &singleton) != 0) {
            char operation[64];
            snprintf(operation, sizeof(operation), "sched_setaffinity CPU %d", cpu);
            perror(operation);
            return 1;
        }

        __cpuid(0, eax, ebx, ecx, edx);
        if (eax < 0x1a || ebx != 0x756e6547 || edx != 0x49656e69 || ecx != 0x6c65746e)
            goto unsupported;
        __cpuid_count(0x1a, 0, eax, ebx, ecx, edx);
        switch (eax >> 24) {
        case 0x40:
            types[cpu] = "performance";
            break;
        case 0x20:
            types[cpu] = "efficiency";
            break;
        default:
            goto unsupported;
        }
    }

    printf("{\"core_types\":{");
    const char *separator = "";
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (types[cpu]) {
            printf("%s\"%d\":\"%s\"", separator, cpu, types[cpu]);
            separator = ",";
        }
    }
    puts("}}");
    return 0;

unsupported:
    puts("{\"core_types\":{}}");
    return 0;
}
