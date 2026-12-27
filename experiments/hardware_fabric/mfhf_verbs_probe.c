/* Local verbs capability probe. No listener, peer connection, or packet transfer. */
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
int main(void) {
 int count=0; struct ibv_device **list=ibv_get_device_list(&count);
 if(!list){perror("ibv_get_device_list");return 2;}
 printf("device_count=%d\n",count);
 for(int i=0;i<count;i++){
  struct ibv_context *ctx=ibv_open_device(list[i]);
  printf("\ndevice=%s\n",ibv_get_device_name(list[i]));
  if(!ctx){printf("open_device=FAIL errno=%d\n",errno);continue;}
  struct ibv_device_attr a; memset(&a,0,sizeof(a));
  int d=ibv_query_device(ctx,&a);
  printf("query_device=%s max_qp=%d max_cq=%d max_qp_wr=%d max_srq=%d\n",d==0?"OK":"FAIL",a.max_qp,a.max_cq,a.max_qp_wr,a.max_srq);
  struct ibv_port_attr p; memset(&p,0,sizeof(p));
  int q=ibv_query_port(ctx,1,&p);
  printf("query_port1=%s state=%d link_layer=%d active_mtu=%d\n",q==0?"OK":"FAIL",p.state,p.link_layer,p.active_mtu);
  struct ibv_pd *pd=ibv_alloc_pd(ctx); printf("alloc_pd=%s\n",pd?"OK":"FAIL");
  struct ibv_cq *cq=pd?ibv_create_cq(ctx,16,NULL,NULL,0):NULL; printf("create_cq=%s\n",cq?"OK":"FAIL");
  struct ibv_qp *qp=NULL;
  if(pd&&cq){struct ibv_qp_init_attr x;memset(&x,0,sizeof(x));x.send_cq=cq;x.recv_cq=cq;x.qp_type=IBV_QPT_RC;x.cap.max_send_wr=8;x.cap.max_recv_wr=8;x.cap.max_send_sge=1;x.cap.max_recv_sge=1;qp=ibv_create_qp(pd,&x);}
  printf("create_rc_qp_without_srq=%s\n",qp?"OK":"FAIL");
  if(qp)ibv_destroy_qp(qp);if(cq)ibv_destroy_cq(cq);if(pd)ibv_dealloc_pd(pd);ibv_close_device(ctx);
 }
 ibv_free_device_list(list);return 0;
}
