# hellofem application layer: mpfem (COMSOL-Java-driven electro-thermal-structural solver)

# ---- mpfem library (app code, links hellofem + muparser) ----
file(GLOB_RECURSE MPFEM_SOURCES CONFIGURE_DEPENDS mpfem/src/*.cpp)
file(GLOB_RECURSE MPFEM_HEADERS CONFIGURE_DEPENDS mpfem/src/*.h)

add_library(mpfem STATIC ${MPFEM_SOURCES} ${MPFEM_HEADERS})
target_include_directories(mpfem PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/mpfem/src)
target_link_libraries(mpfem PUBLIC hellofem muparser::muparser
    AdaptiveTimeStepper::AdaptiveTimeStepper)

# Every physics registers its field kind at start-up, from its own translation
# unit (see FieldRegistration). Link the whole library so the linker keeps
# translation units whose only entry point is their registration.
add_executable(mpfem_app mpfem/main.cpp)
target_link_libraries(mpfem_app PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,mpfem>")

if(HELLOFEM_BUILD_APP_TESTS)
    add_subdirectory(mpfem/tests)
endif()
