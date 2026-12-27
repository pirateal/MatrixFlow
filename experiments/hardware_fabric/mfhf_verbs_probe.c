/* Local verbs capability probe. No listener, peer connection, or packet transfer. */
#include <infiniband/verbs.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

static void try_qp(struct ibv_pd *pd, struct ibv_cq *cq,
                   enum ibv_qp_type type, const char *name) {
    struct ibv_qp_init_attr init;
    memset(&init, 0, sizeof(init));
    init.send_cq = cq;
    init.recv_cq = cq;
    init.qp_type = type;
    init.cap.max_send_wr = 8;
    init.cap.max_recv_wr = 8;
    init.cap.max_send_sge = 1;
    init.cap.max_recv_sge = 1;
    errno = 0;
    struct ibv_qp *qp = ibv_create_qp(pd, &init);
    int saved_errno = errno;
    printf("create_%s_qp=%s errno=%d returned_send_wr=%u returned_recv_wr=%u\n",
           name, qp ? "OK" : "FAIL", qp ? 0 : saved_errno,
           qp ? init.cap.max_send_wr : 0, qp ? init.cap.max_recv_wr : 0);
    if (qp) ibv_destroy_qp(qp);
}

int main(void) {
    int count = 0;
    struct ibv_device **list = ibv_get_device_list(&count);
    if (!list) { perror("ibv_get_device_list"); return 2; }
    printf("device_count=%d\n", count);

    for (int i = 0; i < count; ++i) {
        printf("\ndevice=%s\n", ibv_get_device_name(list[i]));
        errno = 0;
        struct ibv_context *ctx = ibv_open_device(list[i]);
        int open_errno = errno;
        printf("open_device=%s errno=%d\n", ctx ? "OK" : "FAIL", ctx ? 0 : open_errno);
        if (!ctx) continue;

        struct ibv_device_attr attr;
        memset(&attr, 0, sizeof(attr));
        errno = 0;
        int qd = ibv_query_device(ctx, &attr);
        printf("query_device=%s errno=%d phys_port_cnt=%u max_qp=%d max_cq=%d max_qp_wr=%d max_srq=%d\n",
               qd == 0 ? "OK" : "FAIL", qd == 0 ? 0 : errno,
               attr.phys_port_cnt, attr.max_qp, attr.max_cq,
               attr.max_qp_wr, attr.max_srq);

        for (uint8_t port_num = 1; port_num <= attr.phys_port_cnt; ++port_num) {
            struct ibv_port_attr port;
            memset(&port, 0, sizeof(port));
            errno = 0;
            int qp = ibv_query_port(ctx, port_num, &port);
            printf("query_port_%u=%s errno=%d state=%d link_layer=%d active_mtu=%d\n",
                   port_num, qp == 0 ? "OK" : "FAIL", qp == 0 ? 0 : errno,
                   port.state, port.link_layer, port.active_mtu);
        }

        errno = 0;
        struct ibv_pd *pd = ibv_alloc_pd(ctx);
        int pd_errno = errno;
        printf("alloc_pd=%s errno=%d\n", pd ? "OK" : "FAIL", pd ? 0 : pd_errno);
        struct ibv_cq *cq = NULL;
        if (pd) {
            errno = 0;
            cq = ibv_create_cq(ctx, 16, NULL, NULL, 0);
            int cq_errno = errno;
            printf("create_cq=%s errno=%d\n", cq ? "OK" : "FAIL", cq ? 0 : cq_errno);
        }
        if (pd && cq) {
            try_qp(pd, cq, IBV_QPT_RC, "rc");
            try_qp(pd, cq, IBV_QPT_UC, "uc");
            try_qp(pd, cq, IBV_QPT_UD, "ud");
        }
        if (pd && attr.max_srq > 0) {
            struct ibv_srq_init_attr srq_init;
            memset(&srq_init, 0, sizeof(srq_init));
            srq_init.attr.max_wr = 8;
            srq_init.attr.max_sge = 1;
            errno = 0;
            struct ibv_srq *srq = ibv_create_srq(pd, &srq_init);
            int srq_errno = errno;
            printf("create_srq=%s errno=%d\n", srq ? "OK" : "FAIL", srq ? 0 : srq_errno);
            if (srq) ibv_destroy_srq(srq);
        } else {
            printf("create_srq=SKIPPED max_srq=%d\n", attr.max_srq);
        }
        if (cq) ibv_destroy_cq(cq);
        if (pd) ibv_dealloc_pd(pd);
        ibv_close_device(ctx);
    }
    ibv_free_device_list(list);
    return 0;
}
