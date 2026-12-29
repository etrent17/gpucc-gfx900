#include <stdio.h>
extern int answer(void);
int main(void) {
    const int value = answer();
    printf("Integrated GPUCC gfx900 answer() = %d\n", value);
    return value == 42 ? 0 : 1;
}
