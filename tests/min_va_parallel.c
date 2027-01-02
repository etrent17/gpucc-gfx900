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

double helper_01(int x) { return (double)(x + 1); }
double helper_02(int x) { return (double)(x + 2); }
double helper_03(int x) { return (double)(x + 3); }
double helper_04(int x) { return (double)(x + 4); }
double helper_05(int x) { return (double)(x + 5); }
double helper_06(int x) { return (double)(x + 6); }
double helper_07(int x) { return (double)(x + 7); }
double helper_08(int x) { return (double)(x + 8); }
double helper_09(int x) { return (double)(x + 9); }
double helper_10(int x) { return (double)(x + 10); }
double helper_11(int x) { return (double)(x + 11); }
double helper_12(int x) { return (double)(x + 12); }
double helper_13(int x) { return (double)(x + 13); }
double helper_14(int x) { return (double)(x + 14); }
double helper_15(int x) { return (double)(x + 15); }
double helper_16(int x) { return (double)(x + 16); }

int main(void) {
    return 0;
}
