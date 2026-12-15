file(GLOB_RECURSE UCMINFRA_STATUS_SOURCE_FILES "status/*.*")
add_library(infra_status OBJECT ${UCMINFRA_STATUS_SOURCE_FILES})
target_include_directories(infra_status PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(infra_status PUBLIC fmt)

add_subdirectory(logger)

foreach(module template thread time)
    add_library(infra_${module} INTERFACE)
    target_include_directories(infra_${module} INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
