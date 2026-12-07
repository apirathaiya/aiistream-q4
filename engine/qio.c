/* AiiStream Q4 native expert loader: worker threads doing pread, one call per expert from Python.
 *
 * A group is one layer's expert tensors (destination base, file offset of row 0, bytes per
 * expert). qio_load queues one read per tensor and returns a ticket; qio_wait blocks until
 * all of them are done, returns 0 or an errno, and frees the ticket. */
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define PARTS 16
#define QUEUE 8192
#define GROUPS 256

typedef struct { int n, fd[PARTS]; uint8_t *base[PARTS]; int64_t start[PARTS], per[PARTS]; } group_t;
typedef struct { int pending, error; } ticket_t;
typedef struct { int fd; uint8_t *dst; int64_t off, len; ticket_t *ticket; } task_t;

static group_t groups[GROUPS];
static int n_groups;
static task_t queue[QUEUE];
static unsigned head, tail;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t room = PTHREAD_COND_INITIALIZER;
static pthread_cond_t done = PTHREAD_COND_INITIALIZER;
static int started;

static void *worker(void *unused) {
    (void)unused;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    for (;;) {
        pthread_mutex_lock(&lock);
        while (head == tail) pthread_cond_wait(&work, &lock);
        task_t t = queue[head++ % QUEUE];
        pthread_cond_signal(&room);
        pthread_mutex_unlock(&lock);

        int error = 0;
        for (int64_t got = 0; got < t.len;) {
            ssize_t n = pread(t.fd, t.dst + got, (size_t)(t.len - got), t.off + got);
            if (n > 0) got += n;
            else if (n < 0 && errno == EINTR) continue;
            else { error = n < 0 ? errno : EIO; break; }
        }

        pthread_mutex_lock(&lock);
        if (error) t.ticket->error = error;
        if (--t.ticket->pending == 0) pthread_cond_broadcast(&done);
        pthread_mutex_unlock(&lock);
    }
    return NULL;
}

int qio_start(int threads) {
    if (started) return 0;
    for (int i = 0; i < threads; i++) {
        pthread_t thread;
        int rc = pthread_create(&thread, NULL, worker, NULL);
        if (rc) return rc;
        pthread_detach(thread);
    }
    started = 1;
    return 0;
}

int qio_group(int n, const int *fd, const uint64_t *base, const int64_t *start,
              const int64_t *per) {
    if (n < 1 || n > PARTS || n_groups == GROUPS) return -1;
    group_t *g = &groups[n_groups];
    g->n = n;
    for (int i = 0; i < n; i++) {
        g->fd[i] = fd[i];
        g->base[i] = (uint8_t *)(uintptr_t)base[i];
        g->start[i] = start[i];
        g->per[i] = per[i];
    }
    return n_groups++;
}

void *qio_load(int group, int slot, int row) {
    if (group < 0 || group >= n_groups || slot < 0 || row < 0) return NULL;
    group_t *g = &groups[group];
    ticket_t *ticket = calloc(1, sizeof *ticket);
    if (!ticket) return NULL;
    pthread_mutex_lock(&lock);
    ticket->pending = g->n;
    for (int i = 0; i < g->n; i++) {
        while (tail - head == QUEUE) pthread_cond_wait(&room, &lock);
        task_t t = {g->fd[i], g->base[i] + (int64_t)slot * g->per[i],
                    g->start[i] + (int64_t)row * g->per[i], g->per[i], ticket};
        queue[tail++ % QUEUE] = t;
        pthread_cond_signal(&work);
    }
    pthread_mutex_unlock(&lock);
    return ticket;
}

int qio_wait(void *handle) {
    ticket_t *ticket = handle;
    pthread_mutex_lock(&lock);
    while (ticket->pending) pthread_cond_wait(&done, &lock);
    int error = ticket->error;
    pthread_mutex_unlock(&lock);
    free(ticket);
    return error;
}
