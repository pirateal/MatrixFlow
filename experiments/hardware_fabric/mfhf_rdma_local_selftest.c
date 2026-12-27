/* Local-only MANA/verbs RC QP state and memory-transfer diagnostic.
 * No listener, peer address, tunnel, or external network connection is used.
 * Two QPs are created on one local verbs device and addressed through one local GID.
 */
#include <infiniband/verbs.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define BUF_SIZE 4096
#define POLL_LIMIT 2000

static int fail(const char *stage) {
    fprintf(stderr, "FAIL stage=%s errno=%d (%s)\n", stage, errno, strerror(errno));
    return 1;
}
static int modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *a, int mask, const char *stage) {
    errno = 0;
    if (ibv_modify_qp(qp, a, mask)) return fail(stage);
    printf("PASS stage=%s\n", stage);
    return 0;
}
static int poll_one(struct ibv_cq *cq, const char *stage) {
    struct ibv_wc wc;
    for (int i=0; i<POLL_LIMIT; ++i) {
        int n=ibv_poll_cq(cq,1,&wc);
        if (n<0) { errno=EIO; return fail(stage); }
        if (n==1) {
            if (wc.status != IBV_WC_SUCCESS) {
                fprintf(stderr,"FAIL stage=%s wc_status=%d vendor_err=%u\n",stage,wc.status,wc.vendor_err);
                return 1;
            }
            printf("PASS stage=%s opcode=%d bytes=%u\n",stage,wc.opcode,wc.byte_len);
            return 0;
        }
        usleep(1000);
    }
    errno=ETIMEDOUT;
    return fail(stage);
}
static int run_device(struct ibv_device *dev) {
    int rc=1;
    struct ibv_context *ctx=NULL;
    struct ibv_pd *pd=NULL;
    struct ibv_cq *cq=NULL;
    struct ibv_qp *qa=NULL,*qb=NULL;
    struct ibv_mr *mra=NULL,*mrb=NULL;
    char *a=NULL,*b=NULL;
    struct ibv_device_attr da;
    struct ibv_port_attr pa;
    union ibv_gid gid;
    int port=0, gid_index=-1;

    printf("\nDEVICE %s\n",ibv_get_device_name(dev));
    ctx=ibv_open_device(dev); if(!ctx) return fail("open_device");
    memset(&da,0,sizeof(da));
    if(ibv_query_device(ctx,&da)) { fail("query_device"); goto out; }

    for(int p=1;p<=da.phys_port_cnt;p++) {
        memset(&pa,0,sizeof(pa));
        if(ibv_query_port(ctx,(uint8_t)p,&pa)==0 && pa.state==IBV_PORT_ACTIVE &&
           pa.link_layer==IBV_LINK_LAYER_ETHERNET) { port=p; break; }
    }
    if(!port) { errno=ENODEV; fail("find_active_ethernet_port"); goto out; }

    /* Prefer an IPv4-mapped RoCE GID over a link-local GID. GID values
       are deliberately not printed; query_gid alone does not identify GID type. */
    int first_nonzero_gid=-1;
    for(int g=0;g<32;g++) {
        memset(&gid,0,sizeof(gid));
        if(ibv_query_gid(ctx,(uint8_t)port,g,&gid)==0) {
            int nonzero=0;
            for(size_t k=0;k<sizeof(gid.raw);k++) nonzero |= gid.raw[k]!=0;
            if(!nonzero) continue;
            if(first_nonzero_gid<0) first_nonzero_gid=g;
            int ipv4_mapped=1;
            for(int k=0;k<10;k++) if(gid.raw[k]!=0) ipv4_mapped=0;
            if(gid.raw[10]!=0xff || gid.raw[11]!=0xff) ipv4_mapped=0;
            if(ipv4_mapped) { gid_index=g; break; }
        }
    }
    if(gid_index<0) gid_index=first_nonzero_gid;
    if(gid_index<0) { errno=EADDRNOTAVAIL; fail("find_nonzero_gid"); goto out; }
    printf("PASS stage=select_port_gid port=%d gid_index=%d mtu=%d\n",port,gid_index,pa.active_mtu);

    pd=ibv_alloc_pd(ctx); if(!pd) { fail("alloc_pd"); goto out; }
    cq=ibv_create_cq(ctx,32,NULL,NULL,0); if(!cq) { fail("create_cq"); goto out; }
    a=calloc(1,BUF_SIZE); b=calloc(1,BUF_SIZE);
    if(!a||!b) { errno=ENOMEM; fail("allocate_buffers"); goto out; }
    for(int i=0;i<BUF_SIZE;i++) a[i]=(char)((i*37+11)&0xff);
    memset(b,0x5a,BUF_SIZE);
    mra=ibv_reg_mr(pd,a,BUF_SIZE,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_READ|IBV_ACCESS_REMOTE_WRITE);
    mrb=ibv_reg_mr(pd,b,BUF_SIZE,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_READ|IBV_ACCESS_REMOTE_WRITE);
    if(!mra||!mrb) { fail("register_memory"); goto out; }
    printf("PASS stage=register_two_memory_regions bytes_each=%d\n",BUF_SIZE);

    struct ibv_qp_init_attr qi;
    memset(&qi,0,sizeof(qi)); qi.send_cq=cq; qi.recv_cq=cq; qi.qp_type=IBV_QPT_RC;
    qi.cap.max_send_wr=8; qi.cap.max_recv_wr=8; qi.cap.max_send_sge=1; qi.cap.max_recv_sge=1;
    qa=ibv_create_qp(pd,&qi); if(!qa) { fail("create_qp_a"); goto out; }
    memset(&qi,0,sizeof(qi)); qi.send_cq=cq; qi.recv_cq=cq; qi.qp_type=IBV_QPT_RC;
    qi.cap.max_send_wr=8; qi.cap.max_recv_wr=8; qi.cap.max_send_sge=1; qi.cap.max_recv_sge=1;
    qb=ibv_create_qp(pd,&qi); if(!qb) { fail("create_qp_b"); goto out; }
    printf("PASS stage=create_two_rc_qps qpn_a=%u qpn_b=%u\n",qa->qp_num,qb->qp_num);

    struct ibv_qp *qps[2]={qa,qb};
    for(int i=0;i<2;i++) {
        struct ibv_qp_attr x; memset(&x,0,sizeof(x));
        x.qp_state=IBV_QPS_INIT; x.pkey_index=0; x.port_num=port;
        x.qp_access_flags=IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_READ|IBV_ACCESS_REMOTE_WRITE;
        if(modify_qp(qps[i],&x,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS,i?"qp_b_init":"qp_a_init")) goto out;
    }
    for(int i=0;i<2;i++) {
        struct ibv_qp_attr x; memset(&x,0,sizeof(x));
        x.qp_state=IBV_QPS_RTR; x.path_mtu=pa.active_mtu;
        x.dest_qp_num=qps[1-i]->qp_num; x.rq_psn=0;
        x.max_dest_rd_atomic=1; x.min_rnr_timer=12;
        x.ah_attr.is_global=1; x.ah_attr.grh.dgid=gid;
        x.ah_attr.grh.sgid_index=gid_index; x.ah_attr.grh.hop_limit=1;
        x.ah_attr.port_num=port;
        if(modify_qp(qps[i],&x,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER,i?"qp_b_rtr":"qp_a_rtr")) goto out;
    }
    for(int i=0;i<2;i++) {
        struct ibv_qp_attr x; memset(&x,0,sizeof(x));
        x.qp_state=IBV_QPS_RTS; x.timeout=14; x.retry_cnt=7;
        x.rnr_retry=7; x.sq_psn=0; x.max_rd_atomic=1;
        if(modify_qp(qps[i],&x,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC,i?"qp_b_rts":"qp_a_rts")) goto out;
    }

    struct ibv_send_wr wr,*bad=NULL;
    memset(&wr,0,sizeof(wr)); wr.wr_id=0x4d465746; wr.opcode=IBV_WR_RDMA_WRITE;
    wr.send_flags=IBV_SEND_SIGNALED; wr.wr.rdma.remote_addr=(uintptr_t)b;
    wr.wr.rdma.rkey=mrb->rkey;
    struct ibv_sge sge; sge.addr=(uintptr_t)a; sge.length=BUF_SIZE; sge.lkey=mra->lkey;
    wr.sg_list=&sge; wr.num_sge=1;
    errno=0;
    if(ibv_post_send(qa,&wr,&bad)) { fail("post_rdma_write"); goto out; }
    printf("PASS stage=post_rdma_write bytes=%d\n",BUF_SIZE);
    if(poll_one(cq,"poll_rdma_write_completion")) goto out;
    if(memcmp(a,b,BUF_SIZE)!=0) { fprintf(stderr,"FAIL stage=verify_payload\n"); goto out; }
    printf("PASS stage=verify_payload bytes=%d\n",BUF_SIZE);
    printf("RESULT local_rdma_write=PASS sha256_external_validation=required\n");
    rc=0;
out:
    if(qa) ibv_destroy_qp(qa); if(qb) ibv_destroy_qp(qb);
    if(mra) ibv_dereg_mr(mra); if(mrb) ibv_dereg_mr(mrb);
    if(cq) ibv_destroy_cq(cq); if(pd) ibv_dealloc_pd(pd);
    free(a); free(b); if(ctx) ibv_close_device(ctx);
    return rc;
}
int main(void) {
    int n=0, successes=0;
    struct ibv_device **list=ibv_get_device_list(&n);
    if(!list) { perror("ibv_get_device_list"); return 2; }
    printf("device_count=%d\n",n);
    for(int i=0;i<n;i++) if(run_device(list[i])==0) successes++;
    ibv_free_device_list(list);
    printf("SUMMARY local_rdma_selftests_passed=%d devices_seen=%d\n",successes,n);
    return successes?0:1;
}
