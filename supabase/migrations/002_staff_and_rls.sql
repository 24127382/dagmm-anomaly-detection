create table if not exists public.staff (
    id uuid primary key default gen_random_uuid(),
    auth_user_id uuid not null unique references auth.users(id) on delete cascade,
    display_name text not null,
    active boolean not null default true,
    created_at timestamptz not null default now()
);

create table if not exists public.staff_doctors (
    staff_id uuid not null references public.staff(id) on delete cascade,
    doctor_id uuid not null references public.doctors(id) on delete cascade,
    created_at timestamptz not null default now(),
    primary key (staff_id, doctor_id)
);

create or replace function public.current_doctor_id()
returns uuid language sql stable security definer set search_path = public
as $$ select id from public.doctors where auth_user_id = auth.uid() limit 1 $$;

create or replace function public.current_staff_id()
returns uuid language sql stable security definer set search_path = public
as $$ select id from public.staff where auth_user_id = auth.uid() and active limit 1 $$;

create or replace function public.is_staff_assigned_to_doctor(target_doctor_id uuid)
returns boolean language sql stable security definer set search_path = public
as $$ select exists (select 1 from public.staff_doctors sd join public.staff s on s.id = sd.staff_id
    where s.auth_user_id = auth.uid() and s.active and sd.doctor_id = target_doctor_id) $$;

alter table public.doctors enable row level security;
alter table public.staff enable row level security;
alter table public.staff_doctors enable row level security;
alter table public.patients enable row level security;
alter table public.ecg_records enable row level security;
alter table public.diagnoses enable row level security;

-- Remove pre-existing permissive policies so old grants cannot widen these scopes.
do $$
declare policy_row record;
begin
    for policy_row in select policyname from pg_policies
        where schemaname = 'public' and tablename = any(array[
            'doctors', 'staff', 'staff_doctors', 'patients', 'ecg_records', 'diagnoses'
        ])
    loop
        execute format('drop policy %I on public.%I', policy_row.policyname, policy_row.tablename);
    end loop;
end $$;

drop policy if exists doctors_self_read on public.doctors;
create policy doctors_self_read on public.doctors for select to authenticated
using (auth_user_id = auth.uid() or public.is_staff_assigned_to_doctor(id));

drop policy if exists staff_self_read on public.staff;
create policy staff_self_read on public.staff for select to authenticated using (auth_user_id = auth.uid());

drop policy if exists staff_doctors_self_read on public.staff_doctors;
create policy staff_doctors_self_read on public.staff_doctors for select to authenticated
using (staff_id = public.current_staff_id());

drop policy if exists patients_doctor_read on public.patients;
create policy patients_doctor_read on public.patients for select to authenticated
using (primary_doctor_id = public.current_doctor_id());
drop policy if exists patients_staff_read on public.patients;
create policy patients_staff_read on public.patients for select to authenticated
using (public.is_staff_assigned_to_doctor(primary_doctor_id));
drop policy if exists patients_staff_insert on public.patients;
create policy patients_staff_insert on public.patients for insert to authenticated
with check (public.is_staff_assigned_to_doctor(primary_doctor_id));
drop policy if exists patients_staff_update on public.patients;
create policy patients_staff_update on public.patients for update to authenticated
using (public.is_staff_assigned_to_doctor(primary_doctor_id))
with check (public.is_staff_assigned_to_doctor(primary_doctor_id));

drop policy if exists ecg_records_doctor_read on public.ecg_records;
create policy ecg_records_doctor_read on public.ecg_records for select to authenticated
using (exists (select 1 from public.patients p where p.id = patient_id and p.primary_doctor_id = public.current_doctor_id()));
drop policy if exists ecg_records_staff_read on public.ecg_records;
create policy ecg_records_staff_read on public.ecg_records for select to authenticated
using (exists (select 1 from public.patients p where p.id = patient_id and public.is_staff_assigned_to_doctor(p.primary_doctor_id)));

create policy diagnoses_doctor_read on public.diagnoses for select to authenticated
using (doctor_id = public.current_doctor_id());
create policy diagnoses_staff_read on public.diagnoses for select to authenticated
using (exists (select 1 from public.ecg_records r join public.patients p on p.id = r.patient_id
    where r.id = record_id and public.is_staff_assigned_to_doctor(p.primary_doctor_id)));
create policy diagnoses_doctor_update on public.diagnoses for update to authenticated
using (doctor_id = public.current_doctor_id()) with check (doctor_id = public.current_doctor_id());
