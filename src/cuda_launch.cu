/* cuda_launch.cu - cost of one kernel launch: time 100000 launches of an empty kernel. */
#include "cuda_common.h"
__global__ void empty_kernel() {}

int main() {
    const int n = 100000;
    empty_kernel<<<1, 256>>>();                       /* warm-up: loads the module */
    Timer timer;
    for (int k = 0; k < n; k++) empty_kernel<<<1, 256>>>();
    printf("launches=%d seconds_per_launch=%.9f\n", n, timer.stop() / n);
    return 0;
}
