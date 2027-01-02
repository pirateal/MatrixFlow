/* Minimal fixed-function TCP echo service for the HyperCloud guest image.
 * It listens only inside the guest and uppercases bytes for end-to-end proof.
 */
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

int main(void) {
    int server = socket(AF_INET, SOCK_STREAM, 0);
    if (server < 0) return 2;
    int one = 1;
    (void)setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(19391);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(server, (struct sockaddr *)&addr, sizeof(addr)) != 0) return 3;
    if (listen(server, 16) != 0) return 4;
    signal(SIGPIPE, SIG_IGN);
    for (;;) {
        int client = accept(server, NULL, NULL);
        if (client < 0) { if (errno == EINTR) continue; return 5; }
        unsigned char buffer[16384];
        for (;;) {
            ssize_t count = recv(client, buffer, sizeof(buffer), 0);
            if (count == 0) break;
            if (count < 0) { if (errno == EINTR) continue; break; }
            for (ssize_t i = 0; i < count; ++i)
                if (buffer[i] >= 'a' && buffer[i] <= 'z') buffer[i] -= ('a' - 'A');
            size_t sent = 0;
            while (sent < (size_t)count) {
                ssize_t n = send(client, buffer + sent, (size_t)count - sent, 0);
                if (n < 0) { if (errno == EINTR) continue; sent = (size_t)count; break; }
                sent += (size_t)n;
            }
        }
        close(client);
    }
    close(server);
    return 0;
}
