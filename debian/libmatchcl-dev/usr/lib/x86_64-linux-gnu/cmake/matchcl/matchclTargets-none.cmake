#----------------------------------------------------------------
# Generated CMake target import file for configuration "None".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "matchcl::matchcl" for configuration "None"
set_property(TARGET matchcl::matchcl APPEND PROPERTY IMPORTED_CONFIGURATIONS NONE)
set_target_properties(matchcl::matchcl PROPERTIES
  IMPORTED_LOCATION_NONE "${_IMPORT_PREFIX}/lib/x86_64-linux-gnu/libmatchcl.so.0.1.2"
  IMPORTED_SONAME_NONE "libmatchcl.so.0"
  )

list(APPEND _cmake_import_check_targets matchcl::matchcl )
list(APPEND _cmake_import_check_files_for_matchcl::matchcl "${_IMPORT_PREFIX}/lib/x86_64-linux-gnu/libmatchcl.so.0.1.2" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
