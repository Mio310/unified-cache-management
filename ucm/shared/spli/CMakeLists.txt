find_package(Threads REQUIRED)
add_library(spli_core STATIC state.cc runtime.cc statistics.cc ghost.cc scoring.cc eviction.cc)
target_link_libraries(spli_core PUBLIC Threads::Threads)
target_include_directories(spli_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_features(spli_core PUBLIC cxx_std_17)

