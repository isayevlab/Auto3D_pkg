{%- set pydantic_excluded = [
    'construct', 'copy', 'dict', 'from_orm', 'json',
    'parse_file', 'parse_obj', 'parse_raw', 'schema',
    'schema_json', 'update_forward_refs', 'validate',
    'model_computed_fields', 'model_config', 'model_construct',
    'model_copy', 'model_dump', 'model_dump_json', 'model_extra',
    'model_fields', 'model_fields_set', 'model_json_schema',
    'model_parametrized_name', 'model_post_init', 'model_rebuild',
    'model_validate', 'model_validate_json', 'model_validate_strings',
] -%}
{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :show-inheritance:
   :member-order: bysource
{%- set public_methods = [] -%}
{%- for item in methods -%}
   {%- if not item.startswith('_') and item not in pydantic_excluded -%}
      {%- set _ = public_methods.append(item) -%}
   {%- endif -%}
{%- endfor -%}
{%- if public_methods %}

   .. rubric:: Methods

   .. autosummary::
   {% for item in public_methods %}
      ~{{ name }}.{{ item }}
   {%- endfor %}
{%- endif -%}
{%- set public_attributes = [] -%}
{%- for item in attributes -%}
   {%- if not item.startswith('_') and item not in pydantic_excluded -%}
      {%- set _ = public_attributes.append(item) -%}
   {%- endif -%}
{%- endfor -%}
{%- if public_attributes %}

   .. rubric:: Attributes

   .. autosummary::
   {% for item in public_attributes %}
      ~{{ name }}.{{ item }}
   {%- endfor %}
{%- endif %}
