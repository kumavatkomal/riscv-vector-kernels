/**
 * @file utils.c
 * @brief ROVKL utility functions (version, status strings, VLEN detection)
 */

#include "rovkl.h"
#include "rovkl_config.h"
#include "rovkl_internal.h"

const char* rovkl_version(void) {
    return ROVKL_VERSION_STRING;
}

size_t rovkl_get_vlen(void) {
    return rovkl_detect_vlen();
}

const char* rovkl_status_string(rovkl_status_t status) {
    switch (status) {
        case ROVKL_OK:                return "OK";
        case ROVKL_ERR_NULL_PTR:      return "NULL_PTR";
        case ROVKL_ERR_INVALID_SIZE:  return "INVALID_SIZE";
        case ROVKL_ERR_ALLOC:         return "ALLOC";
        case ROVKL_ERR_NOT_POW2:      return "NOT_POW2";
        case ROVKL_ERR_INVALID_PARAM: return "INVALID_PARAM";
        default:                      return "UNKNOWN";
    }
}
