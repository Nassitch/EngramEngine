add_library(engram_jinja STATIC
  jinja/json.cpp
  jinja/lexer.cpp
  jinja/parser.cpp
  jinja/runtime.cpp
  jinja/string.cpp
  jinja/value.cpp
  jinja/unicode.cpp
  jinja/utf8_support.cpp
)
target_include_directories(engram_jinja SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(engram_jinja PUBLIC engram_utf8proc nlohmann_json::nlohmann_json)
