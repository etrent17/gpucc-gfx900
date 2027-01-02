// Step 1 fixture: braced while body
#include <stdarg.h>
int vaarg_while(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int i = 0;
    while (i < n) {
        va_arg(ap, int);
        ++i;
    }
    va_end(ap);
    return n;
}
int main(void) { return 0; }
