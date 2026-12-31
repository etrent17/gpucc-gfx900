#include <stdarg.h>

double sum_va_double(int n, ...) {
    va_list ap;
    va_start(ap, n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += va_arg(ap, double);
    va_end(ap);
    return sum;
}

int main(void) {
    return 0;
}
