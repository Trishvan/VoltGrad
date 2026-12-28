#include <stdint.h>
#include <stdlib.h>
extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss;
extern void initialise_monitor_handles(void);
int main(void);
void reset(void) {
  for (uint32_t *s = &_sidata, *d = &_sdata; d < &_edata;) *d++ = *s++;
  for (uint32_t *d = &_sbss; d < &_ebss;) *d++ = 0;
  initialise_monitor_handles();
  exit(main());
}
void _init(void) {}
void _fini(void) {}
static void hang(void) { for (;;) {} }
__attribute__((section(".vec"), used)) void (*const vec[16])(void) = {(void (*)(void))0x20400000, reset, hang, hang, hang, hang, hang};
