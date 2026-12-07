#include "nvport/nvport.h"
#include "nvlog/nvlog.h"
#include "core/printf.h"
#include "os-interface.h"

extern int guest_system_children_control(void);
extern void probe_message(const char *text);
extern __attribute__((noreturn)) void probe_stop(const char *reason);

void NV_API_CALL out_string(const char *text)
{
    probe_message(text);
}

void NV_API_CALL os_dbg_breakpoint(void)
{
    probe_stop("NVPort debug breakpoint");
}

void NV_API_CALL os_delete_record_for_crashLog(void *buffer)
{
    /* The guest has no OS crash collector. The stock Linux port also
     * has no record to remove when NVLOG frees a tagged buffer. */
    (void)buffer;
}

/* Exercise the lock objects created by the stock logger, including try-lock
 * rejection while busy. Each successful acquisition has a matching release. */
int guest_logger_control(void)
{
    if (nvlogInitCount != 0)
        return 0;
    NVLOG_INIT(NULL);
    PORT_MUTEX *mutex = NvLogLogger.buffersLock;
    PORT_RWLOCK *rw = NvLogLogger.flushCbsLock;
    if (!NvLogLogger.mainLock || !mutex || !rw)
        probe_stop("NVLOG startup returned incomplete locks");
    /* coreInitializeRm calls DBG_INIT with NVLOG still alive. */
    if (!nvDbgInit())
        probe_stop("NVLOG debug initialization failed");
    NVLOG_INIT(NULL);
    NVLOG_DESTROY();
    if (nvlogInitCount != 1 || NvLogLogger.buffersLock != mutex || NvLogLogger.flushCbsLock != rw)
        probe_stop("NVLOG nested client lost the logger");
    portSyncSpinlockAcquire(NvLogLogger.mainLock);
    portSyncSpinlockRelease(NvLogLogger.mainLock);
    portSyncMutexAcquire(mutex);
    if (portSyncMutexAcquireConditional(mutex))
        probe_stop("NVLOG mutex allowed recursive acquisition");
    portSyncMutexRelease(mutex);
    if (!portSyncMutexAcquireConditional(mutex))
        probe_stop("NVLOG mutex failed after release");
    portSyncMutexRelease(mutex);

    portSyncRwLockAcquireRead(rw);
    if (!portSyncRwLockAcquireReadConditional(rw))
        probe_stop("NVLOG concurrent read failed");
    portSyncRwLockReleaseRead(rw);
    if (portSyncRwLockAcquireWriteConditional(rw))
        probe_stop("NVLOG writer acquired an active reader");
    portSyncRwLockReleaseRead(rw);
    if (!portSyncRwLockAcquireWriteConditional(rw))
        probe_stop("NVLOG writer failed after last reader");
    if (portSyncRwLockAcquireReadConditional(rw) || portSyncRwLockAcquireWriteConditional(rw))
        probe_stop("NVLOG writer lost exclusive access");
    portSyncRwLockReleaseWrite(rw);
    portSyncRwLockAcquireWrite(rw);
    portSyncRwLockReleaseWrite(rw);
    int children_ok = guest_system_children_control();
    nvDbgDestroy();
    NVLOG_DESTROY();
    return children_ok && nvlogInitCount == 0 && !NvLogLogger.mainLock &&
           !NvLogLogger.buffersLock && !NvLogLogger.flushCbsLock;
}
