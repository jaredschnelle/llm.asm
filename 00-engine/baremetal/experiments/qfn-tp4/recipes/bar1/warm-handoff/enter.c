/* The sender initramfs contains the signed second kernel and its independent initramfs. */
#include <fcntl.h>
#include <linux/reboot.h>
#include <stdio.h>
#include <string.h>
#include <sys/reboot.h>
#include <sys/syscall.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    if (argc != 2 || getpid() == 1 || access("/warm-sender", F_OK) ||
        !strstr(argv[1], " warm.stage=receive "))
        return 2;
    int kernel = open("/next-kernel", O_RDONLY);
    int initrd = open("/next-initrd", O_RDONLY);
    if (kernel < 0 || initrd < 0 ||
        syscall(SYS_kexec_file_load, kernel, initrd, strlen(argv[1]) + 1, argv[1], 0) < 0) {
        perror("kexec_file_load");
        return 1;
    }
    puts("WARM guest kexec loaded");
    fflush(stdout);
    if (reboot(LINUX_REBOOT_CMD_KEXEC) < 0)
        perror("guest kexec");
    return 1;
}
