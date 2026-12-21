set(UCM_CACHE_CORE "auto" CACHE STRING "Cache implementation: auto, cc, or v2. SPLI requires v2.")
set_property(CACHE UCM_CACHE_CORE PROPERTY STRINGS auto cc v2)
if(UCM_CACHE_CORE STREQUAL "auto")
    if(RUNTIME_ENVIRONMENT STREQUAL "ascend-a5")
        set(CACHE_CORE cc)
    else()
        set(CACHE_CORE v2)
    endif()
elseif(UCM_CACHE_CORE STREQUAL "cc" OR UCM_CACHE_CORE STREQUAL "v2")
    set(CACHE_CORE "${UCM_CACHE_CORE}")
else()
    message(FATAL_ERROR "UCM_CACHE_CORE must be auto, cc, or v2")
endif()
message(STATUS "UCM Cache core: ${CACHE_CORE} (platform=${RUNTIME_ENVIRONMENT})")
file(GLOB_RECURSE UCM_CACHE_STORE_SOURCES "./${CACHE_CORE}/*.cc")
add_library(cachestore SHARED ${UCM_CACHE_STORE_SOURCES})
target_compile_definitions(cachestore PRIVATE
    UCM_RUNTIME_ASCEND_A5=$<STREQUAL:${RUNTIME_ENVIRONMENT},ascend-a5>
)
target_link_libraries(cachestore PUBLIC storeintf trans infra_logger metrics)
if(CACHE_CORE STREQUAL "v2")
    target_link_libraries(cachestore PRIVATE spli_core)
endif()
set_target_properties(cachestore PROPERTIES
    UCM_CACHE_CORE "${CACHE_CORE}"
    INSTALL_RPATH "$ORIGIN/../../shared/metrics"
)
file(RELATIVE_PATH INSTALL_REL_PATH ${UCM_ROOT_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
install(TARGETS cachestore LIBRARY DESTINATION ${INSTALL_REL_PATH} COMPONENT ucm)
