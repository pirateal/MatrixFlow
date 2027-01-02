#define _POSIX_C_SOURCE 200809L
#include <qemu-plugin.h>
#include <glib.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct block_record {
    uint64_t pc;
    uint64_t insns;
    uint64_t executions;
    uint64_t *insn_pc;
    char **disasm;
    char **bytes_hex;
    struct block_record *next;
} block_record;

static block_record *blocks;
static pthread_mutex_t blocks_lock = PTHREAD_MUTEX_INITIALIZER;
static const char *output_path;

static void json_string(FILE *out, const char *value)
{
    const unsigned char *p = (const unsigned char *)(value != NULL ? value : "");
    fputc('"', out);
    for (; *p != '\0'; ++p) {
        switch (*p) {
        case '"': fputs("\\\"", out); break;
        case '\\': fputs("\\\\", out); break;
        case '\n': fputs("\\n", out); break;
        case '\r': fputs("\\r", out); break;
        case '\t': fputs("\\t", out); break;
        default:
            if (*p < 0x20) {
                fprintf(out, "\\u%04x", (unsigned int)*p);
            } else {
                fputc(*p, out);
            }
        }
    }
    fputc('"', out);
}

static void block_exec(unsigned int vcpu_index, void *userdata)
{
    block_record *record = (block_record *)userdata;
    (void)vcpu_index;
    __atomic_fetch_add(&record->executions, 1, __ATOMIC_RELAXED);
}

static void block_translate(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    block_record *record = calloc(1, sizeof(*record));
    size_t i, n;
    if (record == NULL) {
        return;
    }
    record->pc = qemu_plugin_tb_vaddr(tb);
    n = qemu_plugin_tb_n_insns(tb);
    record->insns = n;
    record->insn_pc = calloc(n, sizeof(*record->insn_pc));
    record->disasm = calloc(n, sizeof(*record->disasm));
    record->bytes_hex = calloc(n, sizeof(*record->bytes_hex));
    if (record->insn_pc != NULL && record->disasm != NULL &&
        record->bytes_hex != NULL) {
        for (i = 0; i < n; ++i) {
            struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
            char *text = insn != NULL ? qemu_plugin_insn_disas(insn) : NULL;
            record->insn_pc[i] = insn != NULL ? qemu_plugin_insn_vaddr(insn) : 0;
            if (text != NULL) {
                record->disasm[i] = strdup(text);
                g_free(text);
            }
            if (insn != NULL) {
                const uint8_t *data = qemu_plugin_insn_data(insn);
                size_t size = qemu_plugin_insn_size(insn);
                if (data != NULL && size > 0 && size <= 16) {
                    size_t j;
                    record->bytes_hex[i] = malloc(size * 2 + 1);
                    if (record->bytes_hex[i] != NULL) {
                        for (j = 0; j < size; ++j) {
                            snprintf(record->bytes_hex[i] + j * 2, 3,
                                     "%02x", data[j]);
                        }
                    }
                }
            }
        }
    } else {
        free(record->insn_pc);
        free(record->disasm);
        free(record->bytes_hex);
        record->insn_pc = NULL;
        record->disasm = NULL;
        record->bytes_hex = NULL;
    }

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
        size_t i;
        fprintf(out,
                "{\"type\":\"tb\",\"pc\":\"0x%" PRIx64
                "\",\"guest_insns\":%" PRIu64
                ",\"executions\":%" PRIu64 ",\"instructions\":[",
                record->pc, record->insns, record->executions);
        for (i = 0; i < record->insns; ++i) {
            if (i != 0) {
                fputc(',', out);
            }
            fprintf(out, "{\"pc\":\"0x%" PRIx64 "\",\"disasm\":",
                    record->insn_pc != NULL ? record->insn_pc[i] : 0);
            json_string(out, record->disasm != NULL ? record->disasm[i] : "");
            fputs(",\"bytes\":", out);
            json_string(out, record->bytes_hex != NULL ? record->bytes_hex[i] : "");
            fputc('}', out);
        }
        fputs("]}\n", out);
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

    while (blocks != NULL) {
        size_t i;
        record = blocks;
        blocks = record->next;
        for (i = 0; i < record->insns; ++i) {
            if (record->disasm != NULL) {
                free(record->disasm[i]);
            }
        }
        if (record->bytes_hex != NULL) {
            for (i = 0; i < record->insns; ++i) {
                free(record->bytes_hex[i]);
            }
        }
        free(record->bytes_hex);
        free(record->disasm);
        free(record->insn_pc);
        free(record);
    }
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
