# hellofem 库（单库结构，保持与原骨架一致：GLOB 收集所有模块源文件）
file(GLOB_RECURSE HELLOFEM_SOURCES CONFIGURE_DEPENDS *.cpp *.cc *.c)
file(GLOB_RECURSE HELLOFEM_HEADERS CONFIGURE_DEPENDS *.h *.hpp)

add_library(hellofem STATIC ${HELLOFEM_SOURCES} ${HELLOFEM_HEADERS})

# include 根：hellofem/ 目录（头文件按 <mod>/xxx.h 引用)
target_include_directories(hellofem PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    ${CMAKE_BINARY_DIR} # for config.h
)

target_link_libraries(hellofem PUBLIC hellofem_options spdlog::spdlog TBB::tbb Eigen3::Eigen amgcl::amgcl)

# MKL / PARDISO（可选，见 cmake/Dependencies.cmake）：未配置 MKL 时该 target
# 不存在，la 里也就没有 pardiso 预条件器。
if(TARGET hellofem_mkl)
    target_link_libraries(hellofem PUBLIC hellofem_mkl)
endif()

target_compile_options(hellofem PRIVATE
    $<$<CXX_COMPILER_FRONTEND_VARIANT:GNU>:-Werror>
    # Basis documentation contains LaTeX and diagrams ending in backslashes.
    $<$<CXX_COMPILER_ID:GNU>:-Wno-comment>
)

install(TARGETS hellofem EXPORT hellofemTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(FILES ${HELLOFEM_HEADERS}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hellofem
)
