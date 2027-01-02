#define _POSIX_C_SOURCE 200809L
#include <qemu-plugin.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct block_record {
    uint64_t pc;
    uint64_t insns;
    uint64_t executions;
    struct block_record *next;
} block_record;

static block_record *blocks;
static pthread_mutex_t blocks_lock = PTHREAD_MUTEX_INITIALIZER;
static const char *output_path;

static void block_exec(unsigned int vcpu_index, void *userdata)
{
    block_record *record = (block_record *)userdata;
    (void)vcpu_index;
    __atomic_fetch_add(&record->executions, 1, __ATOMIC_RELAXED);
}

static void block_translate(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    block_record *record = calloc(1, sizeof(*record));
    if (record == NULL) {
        return;
    }
    record->pc = qemu_plugin_tb_vaddr(tb);
    record->insns = qemu_plugin_tb_n_insns(tb);

    pthread_mutex_lock(&blocks_lock);
    record->next = blocks;
    blocks = record;
    pthread_mutex_unlock(&blocks_lock);

    qemu_plugin_register_vcpu_tb_exec_cb(
        tb, block_exec, QEMU_PLUGIN_CB_NO_REGS, record);
    (void)id;
}

static void plugin_exit(qemu_plugin_id_t id, void *userdata)
{
    FILE *out;
    block_record *record;
    uint64_t total_execs = 0, total_insns = 0, block_count = 0;
    (void)id;
    (void)userdata;

    out = fopen(output_path != NULL ? output_path : "tcg-profile.jsonl", "w");
    if (out == NULL) {
        fprintf(stderr, "matrixflow-tcg-profile: cannot open output file\n");
        return;
    }

    pthread_mutex_lock(&blocks_lock);
    for (record = blocks; record != NULL; record = record->next) {
        fprintf(out,
                "{\"type\":\"tb\",\"pc\":\"0x%" PRIx64
                "\",\"guest_insns\":%" PRIu64
                ",\"executions\":%" PRIu64 "}\n",
                record->pc, record->insns, record->executions);
        total_execs += record->executions;
        total_insns += record->insns * record->executions;
        block_count++;
    }
    pthread_mutex_unlock(&blocks_lock);

    fprintf(out,
            "{\"type\":\"summary\",\"translated_blocks\":%" PRIu64
            ",\"block_executions\":%" PRIu64
            ",\"guest_instruction_estimate\":%" PRIu64 "}\n",
            block_count, total_execs, total_insns);
    fclose(out);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id,
                                            const qemu_info_t *info,
                                            int argc, char **argv)
{
    (void)argc;
    (void)argv;
    if (info == NULL || info->version.cur < 1) {
        return -1;
    }
    output_path = getenv("MATRIXFLOW_TCG_PROFILE_OUT");
    qemu_plugin_register_vcpu_tb_trans_cb(id, block_translate);
    qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
    return 0;
}
